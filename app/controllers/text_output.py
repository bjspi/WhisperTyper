"""Text insertion into the focused application and reading its current selection."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Callable, Dict, Generator, Optional

import copykitten
from PyQt6.QtCore import QObject, QTimer

from app.core.env import is_MACOS, is_WINDOWS
from app.core.expert_settings import expert_seconds, expert_value
from app.core.timing import NO_TIMING, OperationTiming
from app.services import paste_diagnostics
from app.services.clipboard import ClipboardSnapshot
from app.services.key_simulation import simulate_shortcut
from app.services.windows_text_input import send_unicode_text, shortcut_modifiers_held
from app.ui.durations import BALLOON_LONG_MS

#: How long a simulated shortcut waits for the user to let go of Shift, Alt and Win, and how often it looks.
_MODIFIER_WAIT_S = 2.0
_MODIFIER_POLL_S = 0.02


class TextOutput(QObject):
    """Insert text via SendInput or clipboard paste; read the selection via a simulated copy."""

    def __init__(
        self, config: Dict[str, Any], tr: Callable[..., str], notify: Callable[..., None], warn_permission: Callable[[str], None]
    ) -> None:
        """``notify`` shows a balloon; ``warn_permission`` explains a missing macOS permission."""
        super().__init__()
        self._queue: deque[tuple[Generator[float, None, None], OperationTiming]] = deque()
        self._generation = 0
        self._config = config
        self._tr = tr
        self._notify = notify
        self._warn_permission = warn_permission
        self._pending_restore: Optional[ClipboardSnapshot] = None
        #: The text this app put on the clipboard for the paste the pending restore belongs to.
        self._pasted_text: Optional[str] = None
        # (operation id, clipboard sequence after writing, pasted text) awaiting the late diagnostics probe.
        self._pending_diagnostics: Optional[tuple[str, int, str]] = None
        self._restore_timer: Any = QTimer(self)
        self._restore_timer.setSingleShot(True)
        self._restore_timer.timeout.connect(self.restore_clipboard_now)

    def _enqueue(self, steps: Generator[float, None, None], timing: OperationTiming = NO_TIMING) -> None:
        """Serialize selections, inserts and explicit copies across event loop turns."""
        self._queue.append((steps, timing))
        if len(self._queue) == 1:
            self._advance()

    def _advance(self) -> None:
        while self._queue:
            steps, timing = self._queue[0]
            try:
                seconds = next(steps)
            except StopIteration:
                self._queue.popleft()
                continue
            except Exception as error:
                logging.error("clipboard_action_failed op=%s error=%s", timing.operation_id, type(error).__name__)
                self._queue.popleft()
                timing.finish("output_failed")
                self._notify(self._tr("clipboard_busy_message"), BALLOON_LONG_MS)
                continue
            if seconds > 0:
                self._delay(seconds)
                return

    def _delay(self, seconds: float) -> None:
        generation = self._generation

        def resume() -> None:
            if generation == self._generation:
                self._advance()

        QTimer.singleShot(round(seconds * 1000), resume)

    def cancel_pending(self) -> None:
        """Invalidate timers and unwind pending clipboard snapshots without sending keys."""
        self._generation += 1
        while self._queue:
            steps, timing = self._queue.popleft()
            steps.close()
            timing.finish("cancelled")
        self.restore_clipboard_now()

    def enqueue_copy(self, action: Callable[[], None], timing: OperationTiming = NO_TIMING) -> None:
        """An explicit copy permanently replaces the clipboard after prior paste waits."""

        def copy() -> Generator[float, None, None]:
            yield 0
            self.restore_clipboard_now()
            action()

        self._enqueue(copy(), timing)

    def _simulate_key_combination(self, char: str) -> bool:
        """Press Ctrl/Cmd+``char`` with the configured key library; fast paste skips its pause."""
        return simulate_shortcut(
            char, alt_lib=bool(self._config.get("alt_clipboard_lib", False)), fast=char == "v" and self._fast_paste_enabled()
        )

    def _capture_clipboard_state(self) -> ClipboardSnapshot:
        """Snapshot the user's clipboard before a temporary copy/paste."""
        if self._pending_restore and self._clipboard_still_ours():
            # A paste-triggered restore is still pending: the clipboard holds the app's temporary
            # text, so the pending snapshot is the user's real content.
            logging.debug("Using pending clipboard restore snapshot as the current clipboard baseline.")
            self._restore_timer.stop()
            snapshot, self._pending_restore = self._pending_restore, None
            return snapshot
        self._pending_restore = None
        return ClipboardSnapshot.capture()

    def _clipboard_still_ours(self) -> bool:
        """Whether the clipboard still holds the pasted text, i.e. nobody copied or cut since."""
        try:
            return copykitten.paste() == self._pasted_text
        except Exception:
            return False  # Never overwrite an unreadable clipboard.

    def _schedule_clipboard_restore(self, snapshot: ClipboardSnapshot, pasted_text: str, delay_ms: int) -> None:
        """
        Delay restoration until the target application has consumed the paste event.

        Sending Ctrl/Cmd+V only queues keyboard input in the target process. Applications
        such as Notepad++ may not execute their paste handler until well after key
        simulation returns, so restoring synchronously can replace the temporary text
        before the target reads it.
        """
        self._pending_restore, self._pasted_text = snapshot, pasted_text
        self._restore_timer.stop()
        self._restore_timer.start(max(0, delay_ms))
        logging.debug("Scheduled clipboard restore %sms after paste.", delay_ms)

    @property
    def restore_pending(self) -> bool:
        """Whether a delayed clipboard restore is still scheduled."""
        return self._pending_restore is not None

    def restore_clipboard_now(self) -> None:
        """Restore the delayed clipboard snapshot (timer expiry, or immediately at quit)."""
        self._restore_timer.stop()
        snapshot, self._pending_restore = self._pending_restore, None
        self._log_paste_outcome()
        if not snapshot:
            return
        if not self._clipboard_still_ours():
            # The user copied or cut something after the paste: that content wins.
            logging.info("Clipboard changed after the paste; the previous content is not restored.")
            return
        try:
            snapshot.restore()
        except Exception as e:
            logging.error("Failed to restore delayed clipboard state error=%s", type(e).__name__)

    @staticmethod
    def _wait_for_modifier_release(valid: Optional[Callable[[], bool]] = None) -> Generator[float, None, bool]:
        """Wait while a held key would change the shortcut (Ctrl+Shift+C instead of Ctrl+C); False if it stays held.

        The hotkey that asked for the text is usually still pressed. ``valid`` ends the wait early.
        """
        for _ in range(round(_MODIFIER_WAIT_S / _MODIFIER_POLL_S)):
            if not shortcut_modifiers_held():
                return True
            if valid is not None and not valid():
                return False
            yield _MODIFIER_POLL_S
        return not shortcut_modifiers_held()

    def get_selected_text(
        self, done: Callable[[str], None], select_all_first: bool = False, *, valid: Optional[Callable[[], bool]] = None
    ) -> None:
        """Read the selected text asynchronously and restore the original rich clipboard."""
        self._enqueue(self._read_selection(done, select_all_first, valid))

    def _read_selection(
        self, done: Callable[[str], None], select_all_first: bool, valid: Optional[Callable[[], bool]]
    ) -> Generator[float, None, None]:
        if valid is not None and not valid():
            return
        self._warn_permission("accessibility")
        released = yield from self._wait_for_modifier_release(valid)
        if valid is not None and not valid():
            return
        if not released:
            logging.warning("Selection not read: a modifier key stays held.")
            done("")
            return
        selected_text = ""
        snapshot: Optional[ClipboardSnapshot] = None
        try:
            snapshot = self._capture_clipboard_state()
            if select_all_first:
                logging.debug("Selecting all text in the focused field before copying selection.")
                self._simulate_key_combination("a")
                yield expert_seconds(self._config, "select_all_settle_ms")
            copykitten.copy("")
            self._simulate_key_combination("c")
            yield expert_seconds(self._config, "copy_settle_ms")
            selected_text = copykitten.paste()
            if not selected_text:
                logging.debug("No text selected (clipboard is empty after copy action).")
        except Exception as e:
            logging.error("Failed to retrieve selected text error=%s", type(e).__name__)
            selected_text = ""
        finally:
            if snapshot:
                try:
                    snapshot.restore()
                except Exception as e:
                    logging.error("Failed to restore clipboard error=%s", type(e).__name__)
        done(selected_text.strip())

    def _fast_paste_delay_s(self) -> float:
        """Fast paste's configurable pause before Ctrl/Cmd+V, clamped to 0-100 ms."""
        try:
            delay_ms = int(self._config.get("fast_paste_delay_ms", 5))
        except (TypeError, ValueError):
            delay_ms = 5
        return max(0, min(100, delay_ms)) / 1000

    def _paste_diagnostics_enabled(self) -> bool:
        """Extra Windows paste logging, for sporadically failed pastes."""
        return is_WINDOWS and bool(self._config.get("paste_diagnostics", False))

    def _log_paste_outcome(self) -> None:
        """Late probe, just before the restore: did another program change the clipboard meanwhile?

        Reading the text here no longer races with the target application's paste.
        """
        pending, self._pending_diagnostics = self._pending_diagnostics, None
        if not pending:
            return
        operation_id, written_sequence, text = pending
        sequence = paste_diagnostics.clipboard_sequence()
        try:
            still_ours = copykitten.paste() == text
        except Exception:
            still_ours = None
        logging.info(
            "paste_diag op=%s stage=before_restore clip_seq_changes=%s clip_text_still_ours=%s %s",
            operation_id,
            sequence - written_sequence,
            still_ours,
            paste_diagnostics.probe(),
        )

    def _fast_paste_enabled(self) -> bool:
        """Skip the fixed paste waits; offered on Windows and macOS only."""
        return (is_WINDOWS or is_MACOS) and bool(self._config.get("fast_paste", False))

    def insert(self, text: str, timing: OperationTiming = NO_TIMING, *, done: Callable[[bool], None]) -> None:
        """Report dispatch once, after all configured paste waits have elapsed."""

        def run() -> Generator[float, None, None]:
            if not text:
                done(True)
                return
            timing.mark("text_commit_start")
            if is_WINDOWS and self._config.get("windows_sendinput_text", False):
                result = self._insert_via_sendinput(text, timing)
                if result is not None:
                    done(result)
                    return
            pasted = yield from self._insert_via_clipboard(text, timing)
            if not pasted:
                self._notify(self._tr("clipboard_busy_message"), BALLOON_LONG_MS)
            done(pasted)

        self._enqueue(run(), timing)

    def _insert_via_sendinput(self, text: str, timing: OperationTiming) -> Optional[bool]:
        """Type via SendInput; None means nothing was accepted and the clipboard may take over."""
        accepted, expected = 0, 0
        can_fallback = True
        with timing.span("sendinput_dispatch"):
            try:
                accepted, expected = send_unicode_text(text)
            except (OSError, ValueError) as error:
                logging.warning("text_input mode=sendinput rejected error=%s", type(error).__name__)
            except Exception as error:
                can_fallback = False
                logging.error("text_input mode=sendinput unknown_failure error=%s", type(error).__name__)
        logging.info("text_input op=%s mode=sendinput accepted_events=%s total_events=%s", timing.operation_id, accepted, expected)
        if expected and accepted == expected:
            timing.mark("text_commit_end")
            return True
        # A partially accepted batch is never retried: the accepted prefix would appear twice.
        if accepted or not can_fallback or not self._config.get("windows_sendinput_fallback", True):
            timing.mark("text_commit_failed")
            self._notify(self._tr("windows_sendinput_failed_message"), BALLOON_LONG_MS)
            return False
        timing.mark("sendinput_fallback")
        logging.info("text_input op=%s mode=clipboard fallback=sendinput_rejected", timing.operation_id)
        return None

    def _insert_via_clipboard(self, text: str, timing: OperationTiming) -> Generator[float, None, bool]:
        """Paste through the clipboard, which handles every character reliably."""
        # Ensure the user is prompted for permissions on macOS before trying to paste.
        self._warn_permission("accessibility")
        yield from self._wait_for_modifier_release()

        fast_paste = self._fast_paste_enabled()
        diagnostics = self._paste_diagnostics_enabled()
        logging.info("text_input op=%s mode=clipboard fast_paste=%s", timing.operation_id, fast_paste)
        snapshot: Optional[ClipboardSnapshot] = None
        try:
            if self._config["restore_clipboard"]:
                with timing.span("clipboard_snapshot"):
                    snapshot = self._capture_clipboard_state()
            with timing.span("clipboard_write"):
                copykitten.copy(text)
            written_sequence = paste_diagnostics.clipboard_sequence()
            prepare_s = self._fast_paste_delay_s() if fast_paste else expert_seconds(self._config, "paste_prepare_ms")
            if prepare_s:
                yield prepare_s
            current_sequence = paste_diagnostics.clipboard_sequence()
            if written_sequence and current_sequence and current_sequence != written_sequence:
                timing.mark("text_commit_failed")
                snapshot = None
                return False
            if diagnostics:
                # An unchanged sequence number proves the clipboard still holds our text,
                # without opening the clipboard right before the target application reads it.
                logging.info(
                    "paste_diag op=%s stage=before_paste text_chars=%s clip_seq_changes=%s %s",
                    timing.operation_id,
                    len(text),
                    current_sequence - written_sequence,
                    paste_diagnostics.probe(),
                )
                self._pending_diagnostics = (timing.operation_id, written_sequence, text)
                if not snapshot:
                    QTimer.singleShot(expert_value(self._config, "clipboard_restore_ms"), self._log_paste_outcome)
            timing.mark("paste_dispatch_start")
            if not self._simulate_key_combination("v"):
                timing.mark("text_commit_failed")
                return False
            timing.mark("paste_dispatch_end")
            timing.mark("text_commit_end")
            if not fast_paste:
                yield expert_seconds(self._config, "paste_settle_ms")
            timing.mark("paste_settle_end")
            return True
        except Exception as e:
            timing.mark("text_commit_failed")
            logging.error("Failed to insert text via clipboard error=%s", type(e).__name__)
            return False
        finally:
            # Once the original state was captured, always put it back—even if copying
            # or simulating the paste fails halfway through the operation.
            if snapshot:
                try:
                    # Fast paste skips the 100 ms waits, so its restore defaults a little later.
                    restore_key = "clipboard_restore_fast_ms" if fast_paste else "clipboard_restore_ms"
                    self._schedule_clipboard_restore(snapshot, text, expert_value(self._config, restore_key))
                except Exception as e:
                    logging.error("Failed to restore clipboard after insertion error=%s", type(e).__name__)
