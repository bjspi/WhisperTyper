"""Start with Windows: the Run key value (faked by conftest's ``run_key``) and the tray switch."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.platform import autostart

COMMAND = [r"C:\Program Files\Python\pythonw.exe", r"C:\Apps\WhisperTyper\run.py"]
COMMAND_LINE = r'"C:\Program Files\Python\pythonw.exe" C:\Apps\WhisperTyper\run.py'


def test_enable_registers_the_quoted_command_and_disable_removes_it(run_key):
    assert not autostart.is_enabled()
    autostart.enable(COMMAND)
    assert run_key == {"WhisperTyper": COMMAND_LINE}
    assert autostart.is_enabled()
    autostart.disable()
    assert run_key == {}
    autostart.disable()  # already off: nothing to remove


def test_refresh_follows_a_moved_installation_but_never_enables(run_key):
    assert autostart.refresh(COMMAND) is False
    assert run_key == {}
    run_key["WhisperTyper"] = r"C:\old\pythonw.exe C:\old\run.py"
    assert autostart.refresh(COMMAND) is True
    assert run_key == {"WhisperTyper": COMMAND_LINE}
    assert autostart.refresh(COMMAND) is False  # already current


def test_a_run_with_a_throwaway_home_folder_leaves_the_start_at_login_alone(monkeypatch, run_key):
    system_integration = pytest.importorskip("app.controllers.system_integration")  # needs Qt
    monkeypatch.setenv(system_integration.SKIP_ENV, "1")
    run_key["WhisperTyper"] = "elsewhere.exe"
    system_integration.SystemIntegration(Mock(config={})).apply()
    assert run_key == {"WhisperTyper": "elsewhere.exe"}


@pytest.fixture
def integration(monkeypatch):
    """apply_now with only the start at login left to do."""
    system_integration = pytest.importorskip("app.controllers.system_integration")  # needs Qt
    monkeypatch.setattr(autostart, "supported", lambda: True)
    monkeypatch.setattr(system_integration, "tray_command", lambda: COMMAND)
    monkeypatch.setattr(system_integration.command_shim, "supported", lambda: False)
    monkeypatch.setattr(system_integration.start_menu, "supported", lambda: False)
    return system_integration


def test_a_new_installation_starts_at_login(integration, run_key):
    assert integration.apply_now({"onboarding_done": False}) == []
    assert run_key == {"WhisperTyper": COMMAND_LINE}


def test_an_existing_installation_keeps_its_choice(integration, run_key):
    assert integration.apply_now({"onboarding_done": True}) == []
    assert run_key == {}


def test_the_settings_switch_shows_and_changes_the_registry(settings_window, tmp_path, monkeypatch, run_key):
    from app.controllers import system_integration

    monkeypatch.setattr(autostart, "supported", lambda: True)
    monkeypatch.setattr(system_integration, "tray_command", lambda: COMMAND)
    window = settings_window()
    path = tmp_path / "config.json"
    switch = window.start_at_login_checkbox
    assert not switch.isChecked()
    switch.setChecked(True)
    assert run_key == {"WhisperTyper": COMMAND_LINE}
    run_key.clear()  # switched off elsewhere meanwhile
    window.refresh_start_at_login_switch()
    assert not switch.isChecked()
    assert "start_at_login" not in json.loads(path.read_text(encoding="utf-8"))


def test_the_settings_search_finds_the_switch_by_autostart():
    from app.core.i18n import UI_LANGUAGES

    for language in UI_LANGUAGES:
        texts = json.loads((Path(__file__).parents[1] / "app" / "lang" / f"{language}.json").read_text(encoding="utf-8"))
        assert "autostart" in texts["start_at_login_checkbox"].casefold(), language


def test_a_failed_switch_is_reported(settings_window, monkeypatch):
    from app.controllers import system_integration

    def refuse(_command_line):
        raise OSError("access denied")

    monkeypatch.setattr(autostart, "supported", lambda: True)
    monkeypatch.setattr(system_integration, "tray_command", lambda: COMMAND)
    monkeypatch.setattr(autostart, "_write_run_value", refuse)
    window = settings_window()
    window.ctx.notifier = Mock()
    window.start_at_login_checkbox.setChecked(True)
    assert "access denied" in window.ctx.notifier.show.call_args.args[0]
    assert not window.start_at_login_checkbox.isChecked()
