"""Local transcription engine on the GUI side: when it runs, with which settings, and its status.

The engine runs only while it is enabled and needed: the "Local" provider is selected for
transcription, or the server for other programs is on. Then it is loaded at startup ("preload")
or for the first recording ("on demand"), and unloaded after the idle time (never while the
server is on). Python installs can add packages on demand. Windows bundles supply a helper.
"""
from __future__ import annotations

import importlib
import json
import logging
import threading
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import QObject, QProcess, pyqtSignal

from app.context import AppContext
from app.core.api_keys import LOCAL_PROVIDER, provider_for_url
from app.core.constants import APP_DATA_DIR
from app.core.env import is_MACOS
from app.local_engine import availability, launch
from app.local_engine.catalog import (
    AUTO_DEVICE,
    DEFAULT_SERVER_PORT,
    DEVICES,
    EngineSettings,
    backend_of,
    resolve_device,
    settings_from_config,
)
from app.local_engine.launch import EngineCommand
from app.local_engine.supervisor import (
    OFF,
    READY,
    EngineStatus,
    Supervisor,
    free_port,
    stop_orphaned_engines,
)
from app.platform import installation
from app.ui.durations import BALLOON_INFO_MS, BALLOON_MAX_MS, BALLOON_NOTICE_MS

#: So much of the end of a background install's output goes to the log.
_SETUP_LOG_CHARS = 4000
#: The engine cannot run with the current installation or device.
UNAVAILABLE = "unavailable"
#: The local engine is offered on Windows and Linux. On macOS it is switched off entirely (no page,
#: no "Local" provider, no tray menu): its GPU backends (CUDA, Intel OpenVINO) do not exist there,
#: the app bundle cannot start ``python -m`` child processes, and it is untested on Macs. An Apple
#: GPU backend (e.g. mlx-whisper) would be the way to offer it there.
LOCAL_ENGINE_SUPPORTED = not is_MACOS
#: Seconds a recording waits for the engine to finish loading before it reports an error.
READY_WAIT_S = 120.0


def local_selected(config: Dict[str, Any]) -> bool:
    """The transcription provider is the local engine."""
    return provider_for_url(str(config.get("api_endpoint", ""))) == LOCAL_PROVIDER


class LocalEngineController(QObject):
    """Decide when the engine runs and expose its status to the settings page and the tray."""

    #: A new :class:`EngineStatus` (GUI thread).
    status_changed = pyqtSignal(object)
    #: The device list was (re)detected.
    devices_changed = pyqtSignal()
    _status_from_thread = pyqtSignal(object)

    def __init__(self, ctx: AppContext) -> None:
        """Nothing runs until ``apply_config`` or a recording needs the engine."""
        super().__init__()
        self._ctx = ctx
        self._config = ctx.config
        self._supervisor = Supervisor(on_change=self._status_from_thread.emit)
        self._status_from_thread.connect(self._on_status)
        self._status = EngineStatus()
        self._internal_port: Optional[int] = None
        #: Detected devices ``[{"id": ..., "name": ...}]``; None until the first detection finished.
        self.devices: Optional[List[Dict[str, str]]] = None
        self.device_errors: Dict[str, str] = {}
        self._detector: Optional[QProcess] = None
        #: The device detection is running.
        self.detecting = False
        #: Start the engine once the device detection is done ("auto" needs its result).
        self._start_after_detection = False
        #: The installer of the background setup, while it runs.
        self._setup_process: Optional[QProcess] = None
        #: Tell the user when the engine is ready for the first time after the background setup.
        self._announce_ready = False

    # --- State ----------------------------------------------------------------------------
    @property
    def status(self) -> EngineStatus:
        """The latest engine status."""
        return self._status

    def enabled(self) -> bool:
        """Local transcription is switched on in the saved settings (never on macOS)."""
        return LOCAL_ENGINE_SUPPORTED and bool(self._config.get("local_engine_enabled", False))

    def server_enabled(self) -> bool:
        """The OpenAI-compatible endpoint for other programs is on."""
        return self.enabled() and bool(self._config.get("local_server_enabled", False))

    def needed(self) -> bool:
        """The engine has a job: local transcription is selected, or the server is on."""
        return self.enabled() and (local_selected(self._config) or self.server_enabled())

    @staticmethod
    def supported() -> bool:
        """Whether the app can start device detection. Only the helper can check its own packages."""
        return not LocalEngineController.support_problem()

    @staticmethod
    def support_problem() -> str:
        """Explain why there is no way to launch the engine on this installation."""
        if not LOCAL_ENGINE_SUPPORTED or (launch.frozen() and not launch.is_WINDOWS):
            return "local_engine_unsupported"
        if launch.frozen() and not launch.helper_path().is_file():
            return "local_engine_helper_missing"
        return ""

    def helper_error(self) -> str:
        """A failed helper or required import prevents startup. Optional GPU errors do not."""
        return self.device_errors.get("engine") or self.device_errors.get("detection", "")

    def device(self) -> Optional[str]:
        """The concrete device for the configured choice (None while "auto" waits for the detection)."""
        choice = str(self._config.get("local_device") or AUTO_DEVICE)
        if choice != AUTO_DEVICE:
            return resolve_device(choice, [])
        if self.devices is None:
            return None
        return resolve_device(choice, [device["id"] for device in self.devices])

    def settings(self) -> Optional[EngineSettings]:
        """What the engine runs with now, or None without a usable device."""
        device = self.device()
        if device is None:
            return None
        return settings_from_config(self._config, device, APP_DATA_DIR, self._port())

    def endpoint(self) -> str:
        """Transcription URL of the running (or starting) engine.

        Known before the device is (the address does not depend on it), so a recording that ends
        while the device detection still runs already knows where to send.
        """
        settings = self._supervisor.settings or self.settings()
        if settings is None:
            settings = settings_from_config(self._config, "cpu", APP_DATA_DIR, self._port())
        return settings.endpoint

    def _port(self) -> int:
        """The configured server port, or a free loopback port kept for this session."""
        if self.server_enabled():
            return int(self._config.get("local_server_port") or DEFAULT_SERVER_PORT)
        if self._internal_port is None:
            self._internal_port = free_port()
        return self._internal_port

    def problem(self) -> str:
        """Translation key of why a local transcription cannot run now, or ""."""
        if self._config.get("local_engine_setup_pending"):
            return "local_engine_setting_up"
        return "local_engine_disabled" if not self.enabled() else self.unavailable_reason()

    def unavailable_reason(self) -> str:
        """Translation key of why the engine cannot run, or "" when it can."""
        if problem := self.support_problem():
            return problem
        if launch.frozen():
            if self.helper_error():
                return "local_engine_helper_failed"
            if self.devices is not None and self.device() not in [device["id"] for device in self.devices]:
                return "local_engine_no_device"
            return ""
        if not availability.engine_installed():
            return "local_engine_packages_missing"
        device = self.device()
        if device is None:
            return "" if self.devices is None else "local_engine_no_device"
        if not availability.backend_ready(backend_of(device)):
            return "local_engine_packages_missing"
        return ""

    # --- Lifecycle ------------------------------------------------------------------------
    def apply_config(self) -> None:
        """Start, restart or stop the engine to match the saved settings."""
        if self._config.get("local_engine_setup_pending"):
            return  # the background setup applies the settings once the packages are there
        logging.info("local_engine_apply enabled=%s local_selected=%s server=%s strategy=%s idle_min=%s device=%s",
                     self.enabled(), local_selected(self._config), self.server_enabled(),
                     self._config.get("local_load_strategy"), self._config.get("local_idle_unload_minutes"),
                     self._config.get("local_device"))
        self._stop_orphans()
        if not self.needed():
            self._start_after_detection = False
            if self._supervisor.wanted or self._status.state != OFF:
                self._supervisor.set_target(None)
            return
        server = self.server_enabled()
        minutes = 0 if server else max(0, int(self._config.get("local_idle_unload_minutes", 0) or 0))
        self._supervisor.idle_unload_s = minutes * 60.0
        preload = server or self._config.get("local_load_strategy", "preload") == "preload"
        if preload or self._supervisor.wanted:
            self._start()

    def _stop_orphans(self) -> None:
        """Stop engines an earlier app instance left running, in the background (the process scan takes a moment).

        Runs with every settings change, so switching local transcription off also frees the memory
        of such a leftover, not only of the engine this instance runs.
        """
        if self.supported():
            threading.Thread(target=stop_orphaned_engines, name="LocalEngineOrphans", daemon=True).start()

    def ensure_running(self) -> None:
        """A local transcription is about to run (recording started): load the engine if it is not."""
        if not (self.enabled() and local_selected(self._config)):
            return
        self._supervisor.touch()
        if not self._supervisor.wanted:
            logging.info("local_engine_load reason=recording")
            self._start()

    def touch(self) -> None:
        """Restart the idle timer (a local transcription just ran)."""
        self._supervisor.touch()

    def _start(self) -> None:
        # A saved device skips detection in Python installs. Bundles always need the helper's import check.
        if self.devices is None and (launch.frozen() or self.device() is None):
            self._start_after_detection = True
            self.detect_devices()
            return
        reason = self.unavailable_reason()
        settings = self.settings() if not reason else None
        if settings is None:
            logging.warning("local_engine_unavailable reason=%s devices=%s errors=%s", reason or "no device",
                            self.devices, self.device_errors)
            self._supervisor.set_target(None)
            self._on_status(EngineStatus(state=UNAVAILABLE, detail=reason or "local_engine_no_device"))
            return
        logging.info("local_engine_target %s", settings.to_json())
        self._supervisor.start_thread()
        self._supervisor.set_target(settings)

    def stop(self) -> None:
        """Unload now (tray / settings); the next local recording loads it again."""
        logging.info("local_engine_unload reason=user")
        self._supervisor.set_target(None, reason="stopped")

    def restart(self) -> None:
        """Restart a running engine, or load a stopped one."""
        if self._supervisor.wanted:
            self._supervisor.restart()
        else:
            self._start()

    def self_test(self) -> None:
        """Run the deep check (a tiny inference) now."""
        logging.info("local_engine_self_test requested by the user")
        self._supervisor.request_deep_check()

    # --- Background setup -----------------------------------------------------------------
    def setup_in_background(self) -> None:
        """Install the missing packages without a window; loading the engine then fetches the model.

        Chosen in the first-start guide, which told the user about the download. A setup that was
        interrupted by quitting stays pending and runs again at the next start.
        """
        if launch.frozen():
            self._start_after_detection = True
            self.detect_devices()
            return
        requirements = availability.install_packages(availability.display_adapters())
        if not requirements:
            self._finish_setup(installed=True)
            return
        command = installation.install_command(requirements)
        if command is None:
            logging.error("local_engine_setup: neither pip nor uv is available")
            self._finish_setup(installed=False)
            return
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.finished.connect(lambda code, _status: self._on_setup_ended(process, code == 0))
        process.errorOccurred.connect(lambda _error: self._on_setup_ended(process, False))
        self._setup_process = process
        logging.info("local_engine_setup start: %s", installation.display_command(command))
        process.start(command[0], command[1:])

    def _on_setup_ended(self, process: QProcess, succeeded: bool) -> None:
        """The installer ended; a failed start reports here too, so only the first report counts."""
        if self._setup_process is not process:
            return
        self._setup_process = None
        output = bytes(process.readAllStandardOutput().data()).decode("utf-8", "replace")
        logging.log(logging.INFO if succeeded else logging.ERROR, "local_engine_setup succeeded=%s output:\n%s",
                    succeeded, output[-_SETUP_LOG_CHARS:])
        process.deleteLater()
        importlib.invalidate_caches()  # the running process must find the new packages
        self._finish_setup(installed=succeeded and availability.engine_installed())

    def _finish_setup(self, *, installed: bool) -> None:
        """End the pending state, tell the user and, with the packages there, load the engine."""
        self._config["local_engine_setup_pending"] = False
        self._ctx.save_config()
        if not installed:
            self._ctx.notifier.show(self._ctx.tr("local_engine_setup_failed"), BALLOON_MAX_MS)
            self.devices_changed.emit()
            return
        self._announce_ready = True
        self._ctx.notifier.show(self._ctx.tr("local_engine_setup_model"), BALLOON_NOTICE_MS)
        self.devices = None
        self._start_after_detection = True
        self.detect_devices()

    def shutdown(self) -> None:
        """Stop the engine process (app quit)."""
        setup, self._setup_process = self._setup_process, None
        if setup is not None:
            # A QProcess destroyed while its child still runs aborts the app at exit.
            setup.kill()
            setup.waitForFinished(3000)
        detector, self._detector = self._detector, None
        if detector is not None:
            # A QProcess destroyed while its child still runs aborts the app at exit.
            detector.kill()
            detector.waitForFinished(3000)
        self._supervisor.shutdown()

    def _on_status(self, status: EngineStatus) -> None:
        if self._announce_ready and status.state == READY:
            self._announce_ready = False
            self._ctx.notifier.show(self._ctx.tr("local_engine_setup_ready"), BALLOON_INFO_MS)
        self._status = status
        self.status_changed.emit(status)

    # --- Devices --------------------------------------------------------------------------
    def detect_devices(self) -> None:
        """Ask a helper process which devices the installed backends see (OpenVINO and CUDA stay out of the app)."""
        if self._detector is not None:
            return
        if not self.supported() or (not launch.frozen() and not availability.engine_installed()):
            self.devices, self.device_errors = [], {}
            self.devices_changed.emit()
            self._detection_finished()
            return
        process = QProcess(self)
        program, *args = EngineCommand.DEVICES.argv()
        process.setProgram(program)
        process.setArguments(args)
        process.setWorkingDirectory(launch.working_directory())
        process.finished.connect(lambda code, _status: self._on_detected(process, code))
        process.errorOccurred.connect(lambda _error: self._on_detected(process, -1))
        self._detector = process
        self.detecting = True
        logging.info("local_engine_devices detecting")
        process.start()
        self.devices_changed.emit()  # pages show "detecting…"

    def _on_detected(self, process: QProcess, code: int) -> None:
        if self._detector is not process:
            return
        self._detector = None
        self.detecting = False
        try:
            if code:
                raise ValueError(f"{process.errorString()} (exit {code})")
            self._read_devices(bytes(process.readAllStandardOutput().data()))
        except ValueError as exc:
            stderr = bytes(process.readAllStandardError().data()).decode("utf-8", "replace").strip()
            self.devices, self.device_errors = [], {"detection": stderr[-500:] or str(exc)}
        logging.info("local_engine_devices %s errors=%s", [d["id"] for d in self.devices or []], self.device_errors)
        process.deleteLater()
        self.devices_changed.emit()
        self._detection_finished()

    def _read_devices(self, output: bytes) -> None:
        """Use the last line after any native library diagnostics. Reject malformed helper output."""
        line = output.decode("utf-8", "replace").strip().rsplit("\n", 1)[-1]
        result = json.loads(line)
        if not isinstance(result, dict) or not isinstance(result.get("devices"), list):
            raise ValueError("Invalid device list")
        errors = result.get("errors", {})
        if not isinstance(errors, dict):
            raise ValueError("Invalid device errors")
        devices = result["devices"]
        for device in devices:
            if not isinstance(device, dict) or not isinstance(device.get("id"), str) or not isinstance(device.get("name"), str):
                raise ValueError("Invalid device entry")
        self.devices = [device for device in devices if device["id"] in DEVICES]
        self.device_errors = {key: str(value) for key, value in errors.items()}

    def _detection_finished(self) -> None:
        """Start the engine that waited for the device list."""
        if launch.frozen() and self._config.get("local_engine_setup_pending"):
            self._config["local_engine_setup_pending"] = False
            self._ctx.save_config()
            problem = self.unavailable_reason()
            self._announce_ready = not problem
            self._ctx.notifier.show(self._ctx.tr(problem or "local_engine_bundle_model"), BALLOON_NOTICE_MS)
        if self._start_after_detection:
            self._start_after_detection = False
            if self.needed() or self._supervisor.wanted:
                self._start()
