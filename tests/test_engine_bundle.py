"""Windows engine helper protocol, process ownership and installation-free setup."""

from __future__ import annotations

import json
import sys
from unittest.mock import Mock

import pytest

from app.core.api_keys import LOCAL_ENDPOINT
from app.local_engine import availability, helper, launch, supervisor
from app.local_engine.launch import EngineCommand


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """Keep resource lookup in source mode while simulating a Windows engine installation."""
    app = tmp_path / "Program Files" / "WhisperTyper.exe"
    app.parent.mkdir()
    monkeypatch.setattr(launch, "frozen", lambda: True)
    monkeypatch.setattr(launch, "is_WINDOWS", True)
    monkeypatch.setattr(sys, "executable", str(app))
    path = app.with_name("WhisperTyperEngine.exe")
    path.touch()
    return path


def test_python_install_uses_modules_and_the_right_interpreter(tmp_path, monkeypatch):
    pythonw = tmp_path / "pythonw.exe"
    pythonw.touch()
    python = tmp_path / "python.exe"
    python.touch()
    monkeypatch.setattr(launch, "is_WINDOWS", True)
    monkeypatch.setattr(sys, "executable", str(pythonw))
    assert EngineCommand.DEVICES.argv() == [str(python), "-m", "app.local_engine.devices"]
    assert EngineCommand.BENCH.argv("a.wav") == [str(python), "-m", "app.local_engine.bench", "a.wav"]
    monkeypatch.setattr(sys, "executable", str(python))
    assert EngineCommand.SERVE.argv() == [str(pythonw), "-m", "app.local_engine.server"]


def test_only_this_installations_server_counts_as_an_engine(bundle):
    assert launch.working_directory() == str(bundle.parent)
    assert EngineCommand.SERVE.argv() == [str(bundle), "serve"]
    assert supervisor.is_engine_process(EngineCommand.SERVE.argv())
    assert not supervisor.is_engine_process(EngineCommand.DEVICES.argv())
    assert not supervisor.is_engine_process(EngineCommand.BENCH.argv("a.wav"))
    assert not supervisor.is_engine_process([str(bundle.parent.parent / bundle.name), "serve"])
    assert not supervisor.is_engine_process([sys.executable, "serve"])
    assert not supervisor.is_engine_process([])


def test_devices_reports_an_import_failure_as_json(monkeypatch, capsys):
    def import_module(module):
        if module == "onnxruntime":
            raise ImportError("missing DLL")

    monkeypatch.setattr(helper.importlib, "import_module", import_module)
    assert helper.main(["devices"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["devices"] == []
    assert "onnxruntime" in result["errors"]["engine"] and "missing DLL" in result["errors"]["engine"]


def test_helper_delegates_to_the_existing_entry_points(monkeypatch):
    from app.local_engine import bench, server

    monkeypatch.setattr(server, "main", Mock(return_value=4))
    monkeypatch.setattr(bench, "main", Mock(return_value=5))
    assert helper.main(["serve"]) == 4
    args = ["a file.wav", "--device", "cpu", "--models-dir", "model dir"]
    assert helper.main(["bench", *args]) == 5
    bench.main.assert_called_once_with(args)


@pytest.fixture
def engine(qapp, bundle, monkeypatch):
    from app.controllers import local_engine

    monkeypatch.setattr(local_engine, "LOCAL_ENGINE_SUPPORTED", True)
    monkeypatch.setattr(local_engine, "QProcess", Mock())
    for function in ("install_packages", "engine_installed", "backend_ready"):
        monkeypatch.setattr(availability, function, Mock(side_effect=AssertionError("checked packages in the GUI")))
    monkeypatch.setattr(local_engine.installation, "install_command", Mock(side_effect=AssertionError("attempted install")))
    ctx = Mock(config=dict(api_endpoint=LOCAL_ENDPOINT, local_engine_enabled=True, local_engine_setup_pending=True), tr=lambda key: key)
    controller = local_engine.LocalEngineController(ctx)
    controller._supervisor = Mock(wanted=False, settings=None)
    yield controller
    controller.shutdown()


def finish_probe(engine, output, code=0):
    process = engine._detector
    process.readAllStandardOutput.return_value.data.return_value = output
    process.readAllStandardError.return_value.data.return_value = b""
    engine._on_detected(process, code)


def test_bundle_setup_launches_helper_then_loads_model_without_pip(engine, bundle):
    assert engine.supported()
    engine.setup_in_background()
    engine._detector.setProgram.assert_called_once_with(str(bundle))
    engine._detector.setArguments.assert_called_once_with(["devices"])
    engine._supervisor.start_thread.assert_not_called()
    finish_probe(engine, b'{"devices":[{"id":"cpu","name":"Processor"}],"errors":{}}')
    assert not engine._config["local_engine_setup_pending"] and not engine.problem()
    assert engine._supervisor.set_target.call_args.args[0].device == "cpu"


def test_missing_helper_never_falls_back_to_the_gui_or_pip(engine, bundle):
    bundle.unlink()
    assert not engine.supported()
    engine.setup_in_background()
    assert engine.problem() == "local_engine_helper_missing"
    assert engine._detector is None
    engine._supervisor.start_thread.assert_not_called()


@pytest.mark.parametrize("output,code", [(b'{"devices":[],"errors":{"engine":"missing av"}}', 0), (b"[]", 0), (b"", 1)])
def test_saved_device_still_requires_a_working_helper(engine, output, code):
    engine._config.update(local_device="cpu", local_engine_setup_pending=False)
    engine.ensure_running()
    finish_probe(engine, output, code)
    assert engine.problem() == "local_engine_helper_failed"
    engine._supervisor.start_thread.assert_not_called()


def test_settings_hide_install_and_show_the_failed_module(settings_window, bundle, monkeypatch):
    from app.controllers import local_engine

    monkeypatch.setattr(local_engine, "LOCAL_ENGINE_SUPPORTED", True)
    monkeypatch.setattr(availability, "install_packages", Mock(side_effect=AssertionError("attempted install")))
    window = settings_window()
    tab = window._local_engine_tab
    monkeypatch.setattr(window.local_engine, "detect_devices", Mock())
    assert tab.request_enable()
    window.local_engine.device_errors = {"engine": "missing onnxruntime"}
    window.local_engine.devices_changed.emit()
    assert tab.install_button.isHidden()
    assert "onnxruntime" in tab.packages_label.text()
