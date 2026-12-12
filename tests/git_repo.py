"""Local Git operations for the release and updater tests."""

import subprocess
from pathlib import Path


def git(repository: Path, *arguments: str) -> None:
    """Run Git in the disposable repository and let pytest capture diagnostics."""
    subprocess.run(["git", *arguments], cwd=repository, check=True, timeout=60)
