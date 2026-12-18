"""Git self-update processes: no terminal prompts, a watchdog, and only a missing git ends a pull early."""

from __future__ import annotations

import sys
import time

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from PyQt6.QtCore import QProcess  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from app.services import updater as updater_module  # noqa: E402
from app.services.releases import Release  # noqa: E402
from app.services.updater import GitUpdater  # noqa: E402

pytestmark = pytest.mark.usefixtures("qapp")


def make_updater(monkeypatch, tmp_path) -> GitUpdater:
    monkeypatch.setattr(updater_module, "find_git_root", lambda: str(tmp_path))
    return GitUpdater()


def test_git_processes_never_prompt_and_are_killed_when_hung(monkeypatch, tmp_path):
    monkeypatch.setattr(updater_module, "GIT_TIMEOUT_MS", 300)
    updater = make_updater(monkeypatch, tmp_path)
    outcomes = []
    process = updater._process(lambda code, status: outcomes.append((code, status)))
    assert process.processEnvironment().value("GIT_TERMINAL_PROMPT") == "0"

    process.start(sys.executable, ["-c", "import time; time.sleep(30)"])
    assert process.waitForStarted(5000)
    deadline = time.monotonic() + 10
    while not outcomes and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert outcomes and outcomes[0][1] == QProcess.ExitStatus.CrashExit
    process.deleteLater()


def test_only_a_missing_git_counts_as_failed_to_start(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    failed_to_start = []
    updater.pull_failed_to_start.connect(lambda: failed_to_start.append(True))
    updater._pull = updater._process(updater._on_pull_finished)

    # A crash (or the watchdog's kill) is followed by ``finished``, which reports the outcome.
    updater._on_pull_error(QProcess.ProcessError.Crashed)
    assert updater._pull is not None and failed_to_start == []

    updater._on_pull_error(QProcess.ProcessError.FailedToStart)
    assert updater._pull is None and failed_to_start == [True]
    updater._on_pull_error(QProcess.ProcessError.FailedToStart)  # No pull: nothing to report.
    assert failed_to_start == [True]


def test_check_ref_survives_a_crash_so_finished_can_clean_up(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    updater._check = updater._process(updater._on_check_finished)
    updater._on_check_error(QProcess.ProcessError.Crashed)
    assert updater._check is not None
    updater._on_check_finished(1, QProcess.ExitStatus.CrashExit)
    assert updater._check is None and not updater.available

    updater._check = updater._process(updater._on_check_finished)
    updater._on_check_error(QProcess.ProcessError.FailedToStart)
    assert updater._check is None and not updater.checking


class _FakeProcess:
    """Stands in for a finished ``git ls-remote`` QProcess."""

    def __init__(self, output: str) -> None:
        self._output = output.encode()

    def readAll(self):
        return type("Bytes", (), {"data": lambda _self: self._output})()

    def deleteLater(self) -> None:
        pass


def _ls_remote(*tags: str) -> str:
    return "".join(f"{index:040x}\trefs/tags/{tag}\n" for index, tag in enumerate(tags))


def test_only_a_newer_published_release_is_offered(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    updater.current = Release(0, 15, 1)
    asked = []
    updater.ask_published = lambda release, answer: asked.append((release, answer))
    started = []
    monkeypatch.setattr(QProcess, "start", lambda self, program, arguments: started.append(arguments))
    answers = []
    updater.checked.connect(answers.append)

    # Commits on main or an older tag are no update.
    updater._check = _FakeProcess(_ls_remote("v0.15.0", "v0.15.1", "v0.16.0-beta"))
    updater._on_check_finished(0, QProcess.ExitStatus.NormalExit)
    assert answers == [True] and asked == [] and not updater.available

    # A tag whose release is not published yet waits for the retry.
    updater._check = _FakeProcess(_ls_remote("v0.15.1", "v0.15.2"))
    updater._on_check_finished(0, QProcess.ExitStatus.NormalExit)
    release, answer = asked.pop()
    assert release == Release(0, 15, 2) and updater.checking
    answer(False)
    assert not updater.checking and not updater.available and updater._unpublished_retry.isActive()

    # A published release is offered once its tag was fetched for the change list.
    updater._check = _FakeProcess(_ls_remote("v0.15.2"))
    updater._on_check_finished(0, QProcess.ExitStatus.NormalExit)
    asked.pop()[1](True)
    assert started[-1][-1] == "+refs/tags/v0.15.2:refs/tags/v0.15.2"
    updater._check = _FakeProcess("")
    updater._on_tag_fetched(Release(0, 15, 2), 0)
    assert updater.latest == Release(0, 15, 2) and not updater.checking
    updater._unpublished_retry.stop()


def test_missing_newest_zip_offers_previous_release_then_rechecks_pending_tag(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    updater.current = Release(0, 21, 0)
    started, probes, checks = [], [], []
    monkeypatch.setattr(QProcess, "start", lambda self, program, arguments: started.append(arguments))
    updater.ask_published = lambda release, answer: probes.append((release.tag, answer))
    updater.checked.connect(checks.append)

    def finish_listing():
        updater._check = _FakeProcess(_ls_remote("v0.22.0", "v0.21.0", "v0.21.1", "v0.22.1"))
        updater._on_check_finished(0, QProcess.ExitStatus.NormalExit)

    def answer(tag, published):
        candidate, callback = probes.pop()
        assert candidate == tag
        callback(published)

    def finish_fetch(tag):
        assert started[-1][-1] == f"+refs/tags/{tag}:refs/tags/{tag}"
        updater._check = _FakeProcess("")
        updater._on_tag_fetched(Release.from_tag(tag), 0)

    finish_listing()
    answer("v0.22.1", False)
    assert updater.checking and not checks and not started
    answer("v0.22.0", True)
    assert updater.checking and not checks and not probes
    finish_fetch("v0.22.0")
    assert updater.latest == Release(0, 22, 0) and checks == [True]
    assert updater._unpublished_retry.isActive()

    # A still pending tag must neither hide nor re-fetch the confirmed fallback.
    updater._unpublished_retry.timeout.emit()
    assert started[-1][0] == "ls-remote"
    finish_listing()
    answer("v0.22.1", False)
    assert not probes and updater.latest == Release(0, 22, 0) and not updater.checking
    assert checks == [True, True] and updater._unpublished_retry.isActive()

    updater._unpublished_retry.timeout.emit()
    finish_listing()
    answer("v0.22.1", True)
    finish_fetch("v0.22.1")
    assert updater.latest == Release(0, 22, 1) and checks == [True, True, True]
    assert not updater._unpublished_retry.isActive()


@pytest.mark.parametrize("final_answer,success", [(False, True), (None, False)])
def test_no_confirmed_update_distinguishes_missing_zips_from_network_failure(monkeypatch, tmp_path, final_answer, success):
    updater = make_updater(monkeypatch, tmp_path)
    updater.current = Release(0, 21, 0)
    checks, probes = [], []
    updater.checked.connect(checks.append)

    def probe(release, answer):
        probes.append(release.tag)
        answer(final_answer if release.tag == "v0.22.0" else False)

    updater.ask_published = probe
    updater._check = _FakeProcess(_ls_remote("v0.21.0", "v0.22.0", "v0.22.1", "v0.22.2"))
    updater._on_check_finished(0, QProcess.ExitStatus.NormalExit)
    assert probes == ["v0.22.2", "v0.22.1", "v0.22.0"]
    assert checks == [success] and not updater.available and not updater.checking
    assert updater._unpublished_retry.isActive()


def test_failed_fetch_of_newly_published_tag_preserves_fallback_and_retry(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    updater.latest = Release(0, 22, 0)
    updater._unpublished_retry.start()
    updater.ask_published = lambda release, answer: answer(True)
    monkeypatch.setattr(QProcess, "start", lambda self, program, arguments: None)
    checks = []
    updater.checked.connect(checks.append)
    updater._check = _FakeProcess(_ls_remote("v0.22.1"))
    updater._on_check_finished(0, QProcess.ExitStatus.NormalExit)
    updater._check = _FakeProcess("offline")
    updater._on_tag_fetched(Release(0, 22, 1), 128)
    assert checks == [False] and not updater.checking
    assert updater.latest == Release(0, 22, 0) and updater._unpublished_retry.isActive()


def test_update_installs_the_version_confirmed_before_the_tray_offer_changed(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    monkeypatch.setattr(updater, "_start_next_step", lambda: None)
    confirmed = Release(0, 22, 0)
    updater.latest = Release(0, 22, 1)
    updater.pull(confirmed)
    assert updater.target == confirmed and updater._pending_steps[-1][-1] == "refs/tags/v0.22.0"
    updater.force_update(confirmed)
    assert updater.target == confirmed and updater._pending_steps[-1][-1] == "refs/tags/v0.22.0"


def test_updates_move_the_checkout_to_the_release_tag(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    started = []
    monkeypatch.setattr(updater, "_start_next_step", lambda: started.append(list(updater._pending_steps)))
    updater.latest = Release(0, 16, 0)

    updater.pull()
    assert started[-1][-1] == ["merge", "--ff-only", "refs/tags/v0.16.0"]
    updater.force_update()
    assert started[-1][-2][:2] == ["stash", "push"]
    assert started[-1][-1] == ["reset", "--hard", "refs/tags/v0.16.0"]
    assert updater.target == Release(0, 16, 0)


def test_a_checkout_of_a_rewritten_release_moves_to_the_new_one(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    updater.current = Release(0, 15, 0)
    updater.latest = Release(0, 16, 0)
    started = []
    monkeypatch.setattr(QProcess, "start", lambda self, program, arguments: started.append(arguments))
    monkeypatch.setattr(updater_module, "current_head", lambda root: "old")
    monkeypatch.setattr(updater_module, "changed_paths", lambda *args: [])
    pristine = []
    monkeypatch.setattr(updater_module, "is_pristine_release", lambda root, tag: pristine.append(tag) or True)
    results = []
    updater.pull_finished.connect(lambda *result: results.append(result))

    def finish(exit_code: int) -> None:
        updater._pull = _FakeProcess("")
        updater._on_pull_finished(exit_code, QProcess.ExitStatus.NormalExit)

    updater.pull()
    finish(0)  # The new tag was fetched,
    finish(128)  # but it does not fast-forward: the installed release is fetched to compare.
    assert started[-1][-1] == "+refs/tags/v0.15.0:refs/tags/v0.15.0" and results == []
    finish(0)
    assert pristine == ["refs/tags/v0.15.0"]
    assert started[-1] == ["reset", "--hard", "refs/tags/v0.16.0"]
    monkeypatch.setattr(updater_module, "current_head", lambda root: "new")
    finish(0)
    assert results[0][:2] == (True, True) and "rewritten" in results[0][2]


def test_a_changed_checkout_still_reports_the_failed_fast_forward(monkeypatch, tmp_path):
    updater = make_updater(monkeypatch, tmp_path)
    updater.current = Release(0, 15, 0)
    updater.latest = Release(0, 16, 0)
    started = []
    monkeypatch.setattr(QProcess, "start", lambda self, program, arguments: started.append(arguments))
    monkeypatch.setattr(updater_module, "current_head", lambda root: "old")
    monkeypatch.setattr(updater_module, "is_pristine_release", lambda root, tag: False)
    results = []
    updater.pull_finished.connect(lambda *result: results.append(result))

    def finish(exit_code: int, output: str = "") -> None:
        updater._pull = _FakeProcess(output)
        updater._on_pull_finished(exit_code, QProcess.ExitStatus.NormalExit)

    updater.pull()
    finish(0)
    finish(128, "fatal: Not possible to fast-forward, aborting.")
    finish(0)
    assert results == [(False, False, "fatal: Not possible to fast-forward, aborting.")]
    assert not any(step[:1] == ["reset"] for step in started)

    # A forced update never takes the detour; nor does an offline fetch of the new tag.
    updater.force_update()
    finish(128)
    updater.pull()
    finish(128)
    assert len(results) == 3 and len(started) == 5
