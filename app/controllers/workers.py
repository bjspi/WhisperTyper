"""One place that runs request workers on their own QThread and tracks them until they finish."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal

from app.services.transcription import UploadThread


class _Task(QObject):
    """Send only a value back to the controller thread."""

    done = pyqtSignal(object)

    def __init__(self, work: Callable[[], Any]) -> None:
        super().__init__()
        self.work = work

    def run(self) -> None:
        try:
            result = self.work()
        except Exception as error:
            logging.warning("background_task_failed error=%s", type(error).__name__)
            result = None
        self.done.emit(result)


class WorkerThreads:
    """Start ``worker.run`` on a fresh QThread; the thread quits on any of the worker's outcomes."""

    def __init__(self) -> None:
        """No threads are running yet."""
        self.accepting = True
        self._running: List[Tuple[QThread, QObject]] = []

    def start(self, worker: Any, outcomes: Sequence[Any], queued: Optional[Callable[[], None]] = None) -> None:
        """Run ``worker`` (whose result handlers are already connected) until an outcome signal fires.

        ``queued`` runs immediately before the thread starts, e.g. to record a timing milestone.
        """
        if not self.accepting:
            return
        thread = QThread()
        worker.moveToThread(thread)
        self._running.append((thread, worker))
        thread.started.connect(worker.run)
        for outcome in outcomes:
            outcome.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._forget(thread, worker))
        if queued is not None:
            queued()
        thread.start()

    def _forget(self, thread: QThread, worker: QObject) -> None:
        """Drop the references of a finished worker so both objects can be collected."""
        if (thread, worker) in self._running:
            self._running.remove((thread, worker))

    @property
    def running(self) -> List[QThread]:
        """Threads that have not finished yet."""
        return [thread for thread, _worker in self._running]

    def submit(self, work: Callable[[], Any], finished: Callable[[Any], None]) -> None:
        """Run blocking work and queue its result on the caller's Qt thread."""
        task = _Task(work)
        task.done.connect(finished)
        self.start(task, (task.done,))

    def drain(self, finished: Callable[[], None], busy: Callable[[], bool], on_timeout: Callable[[], None]) -> None:
        """One grace period for all readers. A slow worker keeps ownership until it exits."""
        self.accepting = False
        deadline = time.monotonic() + 2
        warned = False

        def poll() -> None:
            nonlocal warned
            if not self._running and not UploadThread.active() and not busy():
                finished()
                return
            if not warned and time.monotonic() >= deadline:
                logging.warning(
                    "shutdown_wait workers=%s uploads=%s other_http=%s",
                    [type(worker).__name__ for _, worker in self._running],
                    UploadThread.active(),
                    busy(),
                )
                on_timeout()
                warned = True
            QTimer.singleShot(100 if warned else 20, poll)

        poll()
