"""The self-update only treats the project root itself as a git checkout, and spots a rewritten release."""

from __future__ import annotations

import sys

from app.services import gitutil
from tests.git_repo import git


def test_a_git_directory_in_the_project_root_is_a_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "WhisperTyper"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.setattr(gitutil, "project_root", lambda: str(checkout))
    assert gitutil.find_git_root() == str(checkout)


def test_a_git_file_marks_a_worktree_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "WhisperTyper"
    checkout.mkdir()
    (checkout / ".git").write_text("gitdir: ../.git/worktrees/WhisperTyper\n")
    monkeypatch.setattr(gitutil, "project_root", lambda: str(checkout))
    assert gitutil.find_git_root() == str(checkout)


def test_a_copy_inside_a_foreign_repository_is_no_checkout(tmp_path, monkeypatch):
    # An unpacked zip of the app inside the user's own repository must not offer to pull that one.
    (tmp_path / "theirs" / ".git").mkdir(parents=True)
    copy = tmp_path / "theirs" / "tools" / "WhisperTyper"
    copy.mkdir(parents=True)
    monkeypatch.setattr(gitutil, "project_root", lambda: str(copy))
    assert gitutil.find_git_root() is None


def test_a_frozen_build_is_never_a_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "WhisperTyper"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.setattr(gitutil, "project_root", lambda: str(checkout))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert gitutil.find_git_root() is None


def _release(checkout, tag: str) -> None:
    """Different commit messages give the orphan release its own history."""
    git(checkout, "add", "-A")
    git(checkout, "commit", "-q", "-m", tag)
    git(checkout, "tag", tag)


def test_only_an_untouched_checkout_of_a_rewritten_release_is_pristine(repository):
    checkout = repository
    (checkout / ".gitignore").write_text("config.json\n")
    (checkout / "app.py").write_text("print('v1')\n")
    _release(checkout, "v1.0.0")
    (checkout / "config.json").write_text("{}")  # Ignored files never count.
    # The rewritten tag: same files, a new commit without a common ancestor.
    git(checkout, "checkout", "-q", "--orphan", "rewritten")
    _release(checkout, "v1.0.0-new")
    git(checkout, "checkout", "-q", "v1.0.0")
    root = str(checkout)

    assert gitutil.is_pristine_release(root, "refs/tags/v1.0.0-new")
    (checkout / "notes.txt").write_text("mine")
    assert not gitutil.is_pristine_release(root, "refs/tags/v1.0.0-new")
    (checkout / "notes.txt").unlink()
    (checkout / "app.py").write_text("print('edited')\n")
    assert not gitutil.is_pristine_release(root, "refs/tags/v1.0.0-new")
    assert not gitutil.is_pristine_release(root, "refs/tags/missing")
