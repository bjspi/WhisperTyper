"""Console entry point for WhisperTyperEngine.exe in Windows one-directory bundles."""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing
import sys

from app.local_engine import availability, devices
from app.local_engine.launch import EngineCommand


def probe() -> dict[str, object]:
    """Check imports in the helper's own archive, including native dependencies, before loading a model."""
    for package in availability.COMMON_PACKAGES:
        try:
            importlib.import_module(package.module)
        except Exception as exc:
            return {"devices": [], "errors": {"engine": f"{package.module}: {type(exc).__name__}: {exc}"}}
    return devices.detect(bundled=True)


def main(argv: list[str] | None = None) -> int:
    """Keep the server and benchmark on the same entry points as Python installs."""
    parser = argparse.ArgumentParser(prog="WhisperTyperEngine")
    parser.add_argument("command", choices=[command.value for command in EngineCommand])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = EngineCommand(args.command)
    if command is EngineCommand.BENCH:
        from app.local_engine import bench

        return bench.main(args.arguments)
    if args.arguments:
        parser.error(f"{command.value} takes no arguments")
    if command is EngineCommand.DEVICES:
        print(json.dumps(probe()), flush=True)
        return 0

    from app.local_engine import server

    return server.main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
