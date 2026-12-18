"""Provider-first API sections of the settings window (offscreen Qt, temporary config)."""

from __future__ import annotations

import json
from unittest.mock import Mock, patch

import httpx
import pytest

pytest.importorskip("PyQt6.QtWidgets")

from app.controllers.local_engine import LOCAL_ENGINE_SUPPORTED  # noqa: E402
from app.core.api_keys import LOCAL_ENDPOINT  # noqa: E402

CUSTOM_URL = "http://127.0.0.1:9/v1/audio/transcriptions"
PROFILES = [
    {"id": "g1", "name": "Groq one", "provider": "groq", "key": "gsk-test-one-0000"},
    {"id": "g2", "name": "Groq two", "provider": "groq", "key": "gsk-test-two-0000"},
    {"id": "c1", "name": "Server", "provider": "custom", "key": "custom-test-key"},
]


@pytest.fixture
def make_window(settings_window, tmp_path):
    def build(**config):
        window = settings_window(
            api_key_profiles=PROFILES,
            api_endpoint="https://api.groq.com/openai/v1/audio/transcriptions",
            rephrasing_api_url="https://api.groq.com/openai/v1/chat/completions",
            **config,
        )
        return window, tmp_path / "config.json"

    return build


def save(window):
    with patch.object(window, "_collect_validation_warnings", return_value=[]):
        window.save_settings()


def test_official_provider_uses_the_first_key_and_hides_url_and_selector(make_window):
    window, _path = make_window()
    for task in ("transcription", "rephrasing"):
        widgets = window._task_widgets(task)
        assert widgets.endpoint.isHidden() and widgets.key_profile.isHidden()
        assert widgets.key_status.property("key_status") == "ok" and "Groq one" in widgets.key_status.text()
        assert not widgets.key_choose.isHidden() and widgets.key_add.isHidden()
    assert window._ui_api_key("transcription") == "gsk-test-one-0000"


def test_missing_key_warns_and_offers_the_api_keys_tab(make_window):
    window, _path = make_window()
    window.transcription_provider_selector.setCurrentIndex(window.transcription_provider_selector.findData("openai"))
    assert window.transcription_key_status_label.property("key_status") == "missing"
    assert window.transcription_api_group.property("incomplete") is True
    window.transcription_key_add_button.click()
    assert window.tabs.currentWidget() is window._api_keys_tab


def test_custom_url_survives_switching_to_an_official_provider(make_window):
    window, path = make_window()
    window.transcription_provider_selector.setCurrentIndex(window.transcription_provider_selector.findData("custom"))
    assert not window.api_endpoint_input.isHidden() and not window.transcription_key_profile_selector.isHidden()
    window.api_endpoint_input.setText(CUSTOM_URL)
    # A custom server gets no automatic key (it may belong to another server): it must be chosen.
    assert window._ui_api_key("transcription") == ""
    assert window.transcription_key_status_label.property("key_status") == "missing"
    selector = window.transcription_key_profile_selector
    selector.setCurrentIndex(selector.findData("c1"))
    assert window._ui_api_key("transcription") == "custom-test-key"
    window.transcription_provider_selector.setCurrentIndex(window.transcription_provider_selector.findData("groq"))
    window.transcription_provider_selector.setCurrentIndex(window.transcription_provider_selector.findData("custom"))
    assert window.api_endpoint_input.text() == CUSTOM_URL
    window.transcription_provider_selector.setCurrentIndex(window.transcription_provider_selector.findData("groq"))
    save(window)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["transcription_custom_url"] == CUSTOM_URL
    assert saved["api_endpoint"] == "https://api.groq.com/openai/v1/audio/transcriptions"


def test_chosen_key_persists_until_the_provider_changes(make_window):
    window, path = make_window()
    window.rephrasing_key_choose_button.click()
    assert not window.rephrasing_key_profile_selector.isHidden()
    window.rephrasing_key_profile_selector.setCurrentIndex(window.rephrasing_key_profile_selector.findData("g2"))
    assert window._ui_api_key("rephrasing") == "gsk-test-two-0000"
    save(window)
    assert json.loads(path.read_text(encoding="utf-8"))["rephrasing_key_profile_id"] == "g2"
    assert window.rephrasing_key_profile_selector.isHidden()  # saving closes the selector

    reloaded, _path = make_window()
    assert reloaded.rephrasing_key_profile_selector.isHidden()
    assert reloaded._ui_api_key("rephrasing") == "gsk-test-two-0000"  # the choice itself is kept
    reloaded.rephrasing_provider_selector.setCurrentIndex(reloaded.rephrasing_provider_selector.findData("openai"))
    reloaded.rephrasing_provider_selector.setCurrentIndex(reloaded.rephrasing_provider_selector.findData("groq"))
    assert reloaded.rephrasing_key_profile_selector.currentData() == ""
    assert reloaded.rephrasing_key_profile_selector.isHidden()
    assert reloaded._ui_api_key("rephrasing") == "gsk-test-one-0000"


def test_choosing_the_automatic_key_explicitly_is_stored_as_automatic(make_window):
    window, path = make_window()
    window.rephrasing_key_choose_button.click()
    window.rephrasing_key_profile_selector.setCurrentIndex(window.rephrasing_key_profile_selector.findData("g1"))
    save(window)
    assert json.loads(path.read_text(encoding="utf-8"))["rephrasing_key_profile_id"] == ""
    assert window.rephrasing_key_profile_selector.isHidden()


def test_connection_test_runs_off_the_gui_thread_and_ignores_clicks_meanwhile(make_window):
    import threading

    window, _path = make_window()
    tester = window._connection_tester
    button = window.test_transcription_api_button
    caption = button.text()
    release, probe_thread = threading.Event(), []

    def slow_probe(*_args):
        probe_thread.append(threading.current_thread())
        release.wait(5)
        return "ok", ""

    with (
        patch("app.ui.connection_tester.net.run_transcription_connection_test", side_effect=slow_probe),
        patch("app.ui.connection_tester.request") as internet,
        patch("app.ui.connection_tester.message_dialog") as message_box,
    ):
        tester.test_transcription()
        assert tester.busy and not button.isEnabled()
        assert button.text() == window.translator.tr("api_test_testing_button")
        tester.test_internet()  # one test at a time: ignored while the first one runs
        assert window.test_internet_button.isEnabled() and not internet.called
        release.set()
        tester.wait()
    assert probe_thread and probe_thread[0] is not threading.main_thread()
    assert not tester.busy and button.isEnabled() and button.text() == caption
    assert message_box.inform.call_count == 1
    assert message_box.inform.call_args.args[1] == window.translator.tr("conn_test_title")


def test_groq_probe_retries_429_and_shares_cooldown_with_recordings(make_window):
    window, _path = make_window(groq_key_rotation=True, transcription_key_profile_id="g2")
    limited = httpx.Response(429, headers={"Retry-After": "864"}, json={"error": {"code": "rate_limit_exceeded"}})
    with (
        patch("app.services.net.request", side_effect=[limited, httpx.Response(200, json={"text": ""})]) as post,
        patch("app.ui.connection_tester.message_dialog") as dialog,
    ):
        window.test_transcription_api_button.click()
        window._connection_tester.wait()
    first, second = post.call_args_list
    assert first.kwargs["headers"]["Authorization"] == "Bearer gsk-test-two-0000"
    assert second.kwargs["headers"]["Authorization"] == "Bearer gsk-test-one-0000"
    assert first.kwargs["files"] == second.kwargs["files"]
    assert dialog.inform.call_count == 1
    assert dialog.inform.call_args.args[2] == window.translator.tr("conn_test_ok_rotated")
    assert dialog.inform.call_args.args[-1] == dialog.SUCCESS
    assert [window.ctx.transcription_keys.next_key(window.config) for _ in range(2)] == ["gsk-test-one-0000"] * 2
    assert window.config["transcription_key_profile_id"] == "g2"


def test_connection_tests_take_turns_with_recordings_but_isolate_unsaved_keys(make_window):
    window, _path = make_window(groq_key_rotation=True)
    with (
        patch("app.services.net.request", return_value=httpx.Response(200, json={"text": ""})) as post,
        patch("app.ui.connection_tester.message_dialog"),
    ):

        def probe():
            window._connection_tester.test_transcription()
            window._connection_tester.wait()
            return post.call_args.kwargs["headers"]["Authorization"]

        assert probe() == "Bearer gsk-test-one-0000"
        assert window.ctx.transcription_keys.next_key(window.config) == "gsk-test-two-0000"
        assert probe() == "Bearer gsk-test-one-0000"
        selector = window.transcription_key_profile_selector
        selector.setCurrentIndex(selector.findData("g2"))
        assert probe() == "Bearer gsk-test-two-0000"
        assert probe() == "Bearer gsk-test-one-0000"
        assert window.ctx.transcription_keys.next_key(window.config) == "gsk-test-two-0000"


@pytest.mark.parametrize("enabled,status,count", [(True, 429, 2), (False, 429, 1), (True, 401, 1), (True, 500, 1)])
def test_connection_test_respects_unsaved_rotation_and_reports_exhaustion(make_window, enabled, status, count):
    window, _path = make_window(groq_key_rotation=not enabled)
    window._api_keys_tab.groq_rotation.setChecked(enabled)
    failure = httpx.Response(status, json={"error": {"message": "Requests per day exhausted"}})
    with (
        patch("app.services.net.request", side_effect=[failure] * count) as post,
        patch("app.ui.connection_tester.message_dialog") as dialog,
    ):
        window._connection_tester.test_transcription()
        window._connection_tester.wait()
    assert post.call_count == count
    assert dialog.inform.call_count == 1 and dialog.inform.call_args.args[-1] == dialog.WARNING
    if status == 429:
        message = dialog.inform.call_args.args[2]
        assert "rate limit" in message and "HTTP 429" in message and "Requests per day exhausted" in message


def test_a_tray_provider_switch_saves_only_the_switch_and_keeps_the_chosen_custom_key(make_window):
    window, path = make_window(transcription_custom_url=CUSTOM_URL, transcription_key_profile_id="c1")
    switched = Mock()
    window.transcription_provider_switched.connect(switched)
    window.prompt_input.setPlainText("an unsaved prompt edit")
    window.api_endpoint_input.setText("https://unsaved.example")
    window.select_transcription_provider("custom")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["api_endpoint"] == CUSTOM_URL
    assert saved.get("prompt") != "an unsaved prompt edit"
    # The form follows, so a later Save keeps the switch and the custom server's key.
    assert window.api_endpoint_input.text() == CUSTOM_URL
    assert window._ui_api_key("transcription") == "custom-test-key"
    switched.assert_called_once()


@pytest.mark.skipif(not LOCAL_ENGINE_SUPPORTED, reason="no local engine on this platform")
def test_a_tray_switch_to_local_turns_the_engine_on_and_saves_that(make_window):
    window, path = make_window(local_engine_enabled=False)
    # The provider switch must be testable without probing the host's GPU in a child process.
    with patch.object(window._local_engine_tab, "_ensure_packages", return_value=True), patch.object(window.local_engine, "detect_devices"):
        assert window.select_transcription_provider("local")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["api_endpoint"] == LOCAL_ENDPOINT and saved["local_engine_enabled"] is True


def test_a_declined_engine_install_keeps_the_provider(make_window):
    window, path = make_window(local_engine_enabled=False)
    with patch.object(window._local_engine_tab, "_ensure_packages", return_value=False):
        assert not window.select_transcription_provider("local")
    assert json.loads(path.read_text(encoding="utf-8"))["api_endpoint"].startswith("https://api.groq.com/")


def test_custom_key_follows_only_same_origin_edits(make_window):
    window, _ = make_window()
    window.api_endpoint_input.setText("https://SERVER.example:443/a")
    keys = window.transcription_key_profile_selector
    keys.setCurrentIndex(keys.findData("c1"))
    window.api_endpoint_input.setText("https://server.example/b")
    assert window._ui_api_key("transcription") == "custom-test-key"
    window.api_endpoint_input.setText("https://server.example:444/b")
    assert not window._ui_key_ready("transcription")
    assert window._ui_api_key("transcription") == ""
