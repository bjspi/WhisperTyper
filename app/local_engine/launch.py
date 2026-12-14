"""Commands shared by the GUI, the supervisor and the Windows engine helper."""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path

from app.core.env import is_WINDOWS
from app.platform import installation

HELPER_NAME = "WhisperTyperEngine.exe"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def frozen() -> bool:
    """A frozen app cannot use its executable as a Python interpreter."""
    return bool(getattr(sys, "frozen", False))


def helper_path() -> Path:
    """Only trust a helper shipped next to the app, independent of PATH and the working directory."""
    return Path(sys.executable).with_name(HELPER_NAME)


def working_directory() -> str:
    """Run modules from the project root and the helper from its installation directory."""
    return str(helper_path().parent if frozen() else PROJECT_ROOT)


class EngineCommand(Enum):
    """The helper verbs and their equivalent Python module invocations."""

    DEVICES = "devices"
    SERVE = "serve"
    BENCH = "bench"

    @property
    def module(self) -> str:
        """The server module predates the helper's serve verb."""
        name = "server" if self is EngineCommand.SERVE else self.value
        return f"app.local_engine.{name}"

    def argv(self, *args: str) -> list[str]:
        """Use a console interpreter for JSON output and pythonw for the background server."""
        if frozen():
            if not is_WINDOWS:
                raise OSError("The engine helper is only supported in Windows bundles")
            return [str(helper_path()), self.value, *args]
        if self is EngineCommand.SERVE:
            pythonw = Path(sys.executable).with_name("pythonw.exe")
            program = str(pythonw) if is_WINDOWS and pythonw.is_file() else sys.executable
        else:
            program = installation.console_python()
        return [program, "-m", self.module, *args]
