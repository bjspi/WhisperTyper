"""Layout of the settings window: sidebar pages and rows, expert mode, temperature support."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

QtWidgets = pytest.importorskip("PyQt6.QtWidgets")
from PyQt6 import QtCore  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402

from app.core.env import is_WINDOWS  # noqa: E402
from app.ui.language_flags import flag_pixmap  # noqa: E402
from app.ui.settings.collapsible import CollapsibleSection  # noqa: E402


@pytest.fixture
def window(settings_window):
    return settings_window()


def test_collapsible_section_toggles_its_content(qapp):
    section = CollapsibleSection()
    section.content_layout.addWidget(QtWidgets.QLabel("inside"))
    assert not section.is_expanded() and section.content.isHidden()
    QTest.mouseClick(section.header, Qt.MouseButton.LeftButton)  # anywhere on the header row
    assert section.is_expanded() and not section.content.isHidden()


def test_model_without_temperature_disables_the_slider_and_says_why(window):
    window.rephrasing_provider_selector.setCurrentIndex(window.rephrasing_provider_selector.findData("openai"))
    window.rephrasing_model_input.setCurrentText("gpt-5-mini")
    reason = window.translator.tr("temperature_unsupported_tooltip")
    assert not window.rephrasing_temp_slider.isEnabled()
    assert window.rephrasing_temp_slider.toolTip() == reason == window.rephrasing_temp_label.toolTip()
    window.rephrasing_model_input.setCurrentText("gpt-4.1-mini")
    assert window.rephrasing_temp_slider.isEnabled() and window.rephrasing_temp_label.toolTip() == ""


def test_switching_rephrasing_off_hides_prompts_and_its_hotkey(window):
    prompts_page = window.tabs.indexOf(window.post_rephrasing_tab)
    selector = window.rephrasing_provider_selector
    assert selector.itemData(0) == "off" and selector.currentData() == "openai"
    assert window.tabs.isTabVisible(prompts_page) and not window.pr_hotkey_label.isHidden()

    selector.setCurrentIndex(0)
    assert not window.tabs.isTabVisible(prompts_page)
    assert window.pr_hotkey_display.isHidden() and window.set_pr_hotkey_button.isHidden()
    assert window.rephrasing_model_input.isHidden() and window.test_rephrasing_api_button.isHidden()
    assert not selector.isHidden()
    assert window._nav.isRowHidden(prompts_page)
    assert window.rephrasing_api_url_input.text() == "https://api.openai.com/v1/chat/completions"

    selector.setCurrentIndex(selector.findData("groq"))
    assert window.tabs.isTabVisible(prompts_page) and not window.pr_hotkey_display.isHidden()
    assert not window.rephrasing_model_input.isHidden() and not window.test_rephrasing_api_button.isHidden()
    assert not window._nav.isRowHidden(prompts_page)
    assert "groq" in window.rephrasing_api_url_input.text()


def test_rephrasing_can_be_reenabled_after_loading_off(settings_window):
    window = settings_window(rephrasing_enabled=False)
    prompts_page = window.tabs.indexOf(window.post_rephrasing_tab)
    assert window.rephrasing_provider_selector.currentData() == "off" and window._nav.isRowHidden(prompts_page)
    assert window._save_api_settings() and window.config["rephrasing_enabled"] is False
    window.rephrasing_provider_selector.setCurrentIndex(1)
    assert window._save_api_settings() and window.config["rephrasing_enabled"] is True


def test_the_sidebar_mirrors_the_pages(window):
    assert window.tabs.tabBar().isHidden() and not window._sidebar.isHidden() and not window._page_header.isHidden()
    assert window.tabs.count() == window._nav.count()
    assert all(window.tabs.tabText(index) for index in range(window.tabs.count()))
    recording = next(index for index in range(window.tabs.count()) if window.tabs.widget(index).isAncestorOf(window.hotkeys_group))
    window._nav.setCurrentRow(recording)
    assert window.tabs.currentIndex() == recording and window._page_title.text() == window.tabs.tabText(recording)
    window.tabs.setCurrentWidget(window.general_tab)
    assert window._nav.currentRow() == window.tabs.indexOf(window.general_tab)


def test_rows_follow_their_control_and_toggle_on_click(window):
    checkbox = window.restore_clipboard_checkbox
    row = next(row for row in window._rows if row.checkbox is checkbox)
    assert row.title.text() == checkbox.text() and window.misc_group.isAncestorOf(row)
    before = checkbox.isChecked()
    QTest.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.rect().topLeft() + QtCore.QPoint(5, 5))
    assert checkbox.isChecked() != before
    checkbox.hide()
    assert row.isHidden()
    checkbox.show()
    assert not row.isHidden()
    checkbox.setEnabled(False)
    assert not row.title.isEnabled()


def test_palette_language_dropdown_stays_open_and_enforces_the_limit(settings_window):
    window = settings_window(expert_mode=False, input_language="de", recording_palette_languages=["de", "en"])
    switch = window.recording_palette_language_switch_checkbox
    selector = window.recording_palette_languages_selector
    row = next(row for row in window._rows if row.follow is selector)
    assert row.isHidden() and not selector.isEnabled()
    switch.click()
    assert not row.isHidden() and selector.isEnabled()
    assert selector._summary == [flag_pixmap("en"), flag_pixmap("de")] and window.recording_group.isAncestorOf(row)

    def enabled(code):
        return selector.model().item(selector.findData(code)).isEnabled()

    def click(code):
        view = selector.view()
        index = selector.model().index(selector.findData(code), 0)
        view.scrollTo(index)
        rect = view.visualRect(index)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())

    assert "de" in selector.checked_values() and not enabled("de")
    selector.showPopup()
    try:
        for code in ("", "fr", "es"):
            click(code)
            assert selector.view().isVisible() and code in selector.checked_values()
        assert selector._summary == ["Auto", *(flag_pixmap(code) for code in ("en", "de", "fr", "es"))]
        assert selector.itemText(selector.findData("")) == "Detect language"
        assert not enabled("it")
        click("en")
        assert selector.view().isVisible() and "en" not in selector.checked_values() and enabled("it")
    finally:
        selector.hidePopup()


def test_expert_mode_off_hides_rows_cards_and_pages_in_the_sidebar(settings_window):
    window = settings_window(expert_mode=False)
    assert not window.expert_mode_checkbox.isChecked()
    replacements = window.tabs.indexOf(window._replacements_tab)
    assert not window.tabs.isTabVisible(replacements) and window._nav.isRowHidden(replacements)
    gain_row = next(row for row in window._rows if row.follow is window.gain_input)
    play_sounds_row = next(row for row in window._rows if row.follow is window.play_sounds_checkbox)
    assert gain_row.isHidden() and not play_sounds_row.isHidden()
    # Every row of this card is an expert row, so the card goes with its title.
    assert window.prompts_palette_group.isHidden()
    # Only the start at login (Windows) stays of the system integration.
    assert window.system_integration_group.isHidden() is not is_WINDOWS
    assert not window.recording_group.isHidden() and not window.misc_group.isHidden()
    assert window.second_pass_section.isHidden()
    assert window._local_engine_tab.server_group.isHidden() and not window._local_engine_tab.engine_group.isHidden()

    window.expert_mode_checkbox.click()
    assert window.tabs.isTabVisible(replacements) and not window._nav.isRowHidden(replacements)
    assert not gain_row.isHidden() and not window.prompts_palette_group.isHidden()
    assert not window.second_pass_section.isHidden() and not window._local_engine_tab.server_group.isHidden()


def test_expert_mode_is_remembered_and_keeps_hidden_values_on_save(settings_window, tmp_path, monkeypatch):
    monkeypatch.setattr("app.ui.message_dialog.inform", Mock())
    window = settings_window(expert_mode=True, gain_db=6.0)
    window.expert_mode_checkbox.click()
    stored = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert stored["expert_mode"] is False

    window.save_settings()
    stored = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert stored["gain_db"] == 6.0 and stored["expert_mode"] is False


def test_expert_mode_and_the_page_must_both_allow_a_setting(settings_window):
    window = settings_window(expert_mode=False)
    temperature = window.rephrasing_temp_slider
    temperature_row = next(row for row in window._rows if row.follow is temperature)
    format_row = next(row for row in window._rows if row.follow is window.recording_format_selector)
    temperature.hide()
    temperature.show()
    assert temperature_row.isHidden()
    window.expert_mode_checkbox.click()
    assert not temperature_row.isHidden()
    assert format_row.isHidden()  # The AAC probe has not offered the selector yet.
    window.recording_format_selector.show()
    assert not format_row.isHidden()


def test_switching_expert_mode_off_leaves_a_hidden_page_for_a_visible_one(settings_window):
    window = settings_window(expert_mode=True)
    window.tabs.setCurrentWidget(window._replacements_tab)
    window.expert_mode_checkbox.click()
    assert window.tabs.currentWidget() is not window._replacements_tab
    assert window.tabs.isTabVisible(window.tabs.currentIndex())
    assert window._nav.currentRow() == window.tabs.currentIndex()
    assert window._page_title.text() == window.tabs.tabText(window.tabs.currentIndex())


def test_invalid_rules_on_a_hidden_page_switch_expert_mode_on_to_show_them(settings_window, monkeypatch):
    window = settings_window(expert_mode=False)
    monkeypatch.setattr("app.ui.message_dialog.inform", Mock())
    window._replacements_tab.editor.setPlainText("only one field")
    window.save_settings()
    assert window.expert_mode_checkbox.isChecked() and window.tabs.currentWidget() is window._replacements_tab
