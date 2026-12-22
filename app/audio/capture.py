"""Microphone capture: device/stream ownership plus the two PyAudio capture strategies.

* :class:`MicrophoneInput` owns the capture PyAudio instance and the cached input stream,
  opened on the best available device candidate.
* :class:`HotMicCapture` keeps the microphone open (Windows prewarm): a pre-roll buffer avoids
  clipped first words, and stopping retains the block that was being read at that moment.
* :class:`OnDemandCapture` opens the microphone per recording on a reader thread.

No Qt and no app state: callers pass the config accessor and callbacks.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

import pyaudio

from app.audio.device_selector import InputDeviceSelector
from app.core.env import is_MACOS
from app.core.textutil import demojibake
from app.core.timing import NO_TIMING, OperationTiming

#: Pause before reopening the stream after a failed read, so a broken driver is not hammered.
_READ_RETRY_S = 0.2
#: Longest pause between open attempts while no microphone can be opened (doubling from ``_READ_RETRY_S``).
_OPEN_RETRY_MAX_S = 3.0
#: Ceiling for waiting on the in-flight read at stop, for a hung audio driver.
_TAIL_WAIT_S = 0.25
#: Ceiling for joining a reader thread; a driver read that never returns must not freeze the GUI.
_JOIN_WAIT_S = 1.5
#: A pause between two blocks of the warm microphone longer than this is logged (``hotmic_gap``);
#: a block normally arrives every 64 ms.
_GAP_LOG_S = 0.15
#: Pre-roll kept while idle, so the first words before the hotkey are not clipped.
_PREROLL_S = 0.75


def _preroll_blocks(samplerate: int, chunk_size: int) -> int:
    """Number of blocks that hold ``_PREROLL_S`` of audio at the given rate."""
    return max(1, int(samplerate * _PREROLL_S / chunk_size))


class MicrophoneInput:
    """Own the capture PyAudio instance and the cached input stream."""

    def __init__(self, config: Callable[[], Mapping[str, Any]], samplerate: int, chunk_size: int,
                 on_device_fallback: Callable[[str], None]) -> None:
        """Bind the config accessor, the app sample rate and a notifier for device fallbacks."""
        self._config = config
        self.target_samplerate = samplerate
        self.chunk_size = chunk_size
        self._on_device_fallback = on_device_fallback
        self._audio: Optional[pyaudio.PyAudio] = None
        self._stream: Any = None
        self._fallback_notified: Optional[str] = None
        #: Rate of the last opened stream; a failed reopen keeps it, because it describes the audio recorded so far.
        self.samplerate = samplerate
        self.device_index: Optional[int] = None
        self.device_name = ""
        self.devices = InputDeviceSelector(config, samplerate, self.pyaudio)

    def pyaudio(self, refresh: bool = False) -> pyaudio.PyAudio:
        """Return the dedicated capture PyAudio instance, recreating it when ``refresh`` is set."""
        if refresh and self._audio:
            self.terminate()
        if not self._audio:
            self._audio = pyaudio.PyAudio()
        return self._audio

    def terminate(self) -> None:
        """Tear down the capture PyAudio instance."""
        if not self._audio:
            return
        try:
            self._audio.terminate()
        except Exception:
            pass
        self._audio = None

    @property
    def stream_open(self) -> bool:
        """Whether an input stream is open (a warm microphone reads from it already)."""
        return self._stream is not None

    def open(self, timing: OperationTiming = NO_TIMING) -> Any:
        """Return the cached input stream, opening the first usable device candidate.

        ``timing`` (a starting recording) gets the phases of a real open: PyAudio start-up,
        device candidates, the stream itself and the display name.
        """
        if self._stream:
            return self._stream
        # macOS: refresh the backend per recording to avoid stale CoreAudio device snapshots
        # after app replacement, permission changes or device switches.
        with timing.span("pyaudio_init"):
            audio = self.pyaudio(refresh=is_MACOS)
        last_error: Optional[Exception] = None
        failed: list[str] = []
        with timing.span("device_candidates"):
            candidates = self.devices.preferred_input_stream_candidates(audio)
        timing.mark("stream_open_start")
        for candidate in candidates:
            try:
                self._stream = open_input_stream(audio, candidate, self.chunk_size)
            except Exception as e:
                last_error = e
                failed.append(candidate["name"])
                logging.warning(
                    "Could not open audio input stream on "
                    f"'{candidate['name']}' (index={candidate['index']}, rate={candidate['samplerate']} Hz): {e}"
                )
                continue
            timing.mark("stream_open_end")
            self.samplerate = candidate["samplerate"]
            self.device_index = candidate["index"]
            self.device_name = candidate["name"]
            # The first full name may enumerate every device (MME cuts names at 31 characters).
            with timing.span("device_name"):
                if candidate["index"] is None:
                    self.device_name = _default_input_name(audio) or self.device_name
                self.device_name = self.devices.display_name(self.device_name)
            configured = str(self._config().get("input_device_name", "") or "").strip()
            logging.info(
                f"Opened audio input stream on '{self.device_name}' "
                f"(index={self.device_index}, rate={self.samplerate} Hz, "
                f"configured={configured or 'system default'!r}, candidates={len(candidates)}, "
                f"failed_attempts={len(failed)})."
            )
            self._report_fallback(candidate, failed)
            return self._stream

        self.device_index = None
        self.device_name = ""
        self.terminate()
        if last_error:
            raise last_error
        raise RuntimeError("No usable audio input device could be opened.")

    def close(self) -> None:
        """Close the cached input stream."""
        if not self._stream:
            return
        for action in (self._stream.stop_stream, self._stream.close):
            try:
                action()
            except Exception:
                pass
        self._stream = None
        if is_MACOS:
            self.terminate()

    def _report_fallback(self, candidate: Mapping[str, Any], failed: list[str]) -> None:
        """Notify once per configured device when it is connected but failed to open.

        A configured device that is not connected (a headset at another desk, a closed laptop)
        quietly falls back to the system default; the device selector logs that.
        """
        configured = str(self._config().get("input_device_name", "") or "").strip()
        if not (configured and candidate.get("index") is None):
            # Configured device opened (or none configured): a future fallback may notify again.
            self._fallback_notified = None
            return
        if configured not in failed:
            return
        if self._fallback_notified != configured:
            self._fallback_notified = configured
            logging.warning(
                f"Configured input device {configured!r} could not be opened; "
                "recording from the system default instead."
            )
            self._on_device_fallback(configured)


def _default_input_name(audio: pyaudio.PyAudio) -> str:
    """Name of the device PortAudio opens as its default input, or "" when it is unknown."""
    try:
        return demojibake(str(audio.get_default_input_device_info().get("name", ""))).strip()
    except Exception:
        return ""


def open_input_stream(audio: pyaudio.PyAudio, candidate: Mapping[str, Any], chunk_size: int) -> Any:
    """Open a 16-bit input stream for one device candidate (index None = system default)."""
    kwargs: dict[str, Any] = {
        "format": pyaudio.paInt16,
        "channels": candidate["channels"],
        "rate": candidate["samplerate"],
        "input": True,
        "frames_per_buffer": chunk_size,
    }
    if candidate["index"] is not None:
        kwargs["input_device_index"] = candidate["index"]
    return audio.open(**kwargs)


@dataclass
class _PendingStop:
    """A stop request waiting for the read that was in flight when the user stopped."""

    timing: OperationTiming
    frames: list[bytes]
    done: threading.Event = field(default_factory=threading.Event)


class HotMicCapture:
    """Keep the microphone open with a pre-roll buffer; retain the in-flight block at stop."""

    def __init__(self, mic: MicrophoneInput, *, idle_expired: Callable[[], bool],
                 on_block: Callable[[bytes], None],
                 on_recording_audio: Optional[Callable[[], None]] = None,
                 on_failure: Optional[Callable[[], None]] = None) -> None:
        """Bind the microphone, the idle-timeout check and the level-meter callback.

        ``on_recording_audio`` is called once per recording (reader thread) when the first block
        captured after the start lands in the recording: the microphone is really delivering.
        ``on_failure`` is called once per recording (reader thread) when the microphone cannot be
        opened while that recording is running.
        """
        self._mic = mic
        self._idle_expired = idle_expired
        self._on_block = on_block
        self._on_recording_audio = on_recording_audio
        self._on_failure = on_failure
        self._announce_audio = False
        self._failure_reported = False
        #: Timing of the recording that is starting, until its first block arrived.
        self._start_timing: OperationTiming = NO_TIMING
        self._lock = threading.Lock()
        self._recording = False
        self._paused = False
        self._frames: list[bytes] = []
        # Sized for the app rate; resized once the stream opened at the device's native rate.
        self._preroll_samplerate = mic.target_samplerate
        self._preroll: deque[bytes] = deque(maxlen=_preroll_blocks(mic.target_samplerate, mic.chunk_size))
        self._read_pending = False
        # Monotonic times of the last block and of the start of the read in flight (diagnostics).
        self._last_block_at: Optional[float] = None
        self._read_started_at: Optional[float] = None
        self._pending_stop: Optional[_PendingStop] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        # Cuts the pause between open attempts short: a stop or a starting recording must not wait for it.
        self._wake = threading.Event()

    @property
    def running(self) -> bool:
        """Whether the background reader thread is alive."""
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        """Start the background reader if it is not running yet."""
        if self.running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="HotMicCapture", daemon=True)
        self._thread.start()

    def stop(self) -> bool:
        """Stop the reader and close the stream; return whether the reader really stopped.

        The reader is joined before the stream closes, because closing mid-read segfaults
        PortAudio. A reader stuck in a driver read keeps the stream (it closes it once the read
        returns) and stays the reader, so no second one is started next to it. Without a live
        reader the shared stream is left alone: a reader that ended (idle timeout) closed it
        itself, and an on-demand take may be reading it now.
        """
        self._running = False
        self._wake.set()
        thread, self._thread = self._thread, None
        if thread is None or not thread.is_alive():
            return True
        thread.join(timeout=_JOIN_WAIT_S)
        if thread.is_alive():
            self._thread = thread
            logging.warning(f"Background audio capture thread did not stop within {_JOIN_WAIT_S}s; "
                            "the stream stays open until its read returns.")
            return False
        self._mic.close()
        return True

    def start_recording(self, timing: OperationTiming = NO_TIMING) -> None:
        """Begin a recording that already contains the pre-roll; ``timing`` gets its first-audio phases."""
        with self._lock:
            self._frames = list(self._preroll)
            self._recording = True
            self._paused = False
            self._announce_audio = True
            self._failure_reported = False
            self._start_timing = timing
            now = time.monotonic()
            last_block_age = None if self._last_block_at is None else (now - self._last_block_at) * 1000
            read_in_flight = None if self._read_started_at is None else (now - self._read_started_at) * 1000
        logging.info("hotmic_start op=%s last_block_age_ms=%s read_in_flight_ms=%s reader_alive=%s",
                     timing.operation_id, _ms(last_block_age), _ms(read_in_flight), self.running)
        # A reader pausing between failed open attempts retries right away for the recording.
        self._wake.set()

    def restart_recording(self) -> None:
        """Discard the take so far and keep recording; audio from before the restart is not kept."""
        with self._lock:
            if self._recording:
                self._frames = []
                self._paused = False

    def set_paused(self, paused: bool) -> None:
        """While paused, blocks are not kept; the audio before and after the pause is."""
        with self._lock:
            self._paused = paused

    def stop_recording(self, timing: OperationTiming) -> Callable[[], list[bytes]]:
        """Stop now and attach the in-flight read; the returned function waits for it and yields the audio."""
        with self._lock:
            self._recording = False
            # A block read while paused does not belong to the take.
            pending = _PendingStop(timing, self._frames) if self._read_pending and not self._paused else None
            self._paused = False
            self._pending_stop = pending

        def collect() -> list[bytes]:
            if pending:
                self._wait_for_tail(pending)
            with self._lock:
                return list(self._frames)
        return collect

    def cancel_recording(self) -> None:
        """Stop without attaching the in-flight block."""
        with self._lock:
            self._recording = False
            self._paused = False

    def _wait_for_tail(self, pending: _PendingStop) -> None:
        """Wait for the in-flight read; on timeout detach it so it can no longer modify the result."""
        timing = pending.timing
        timing.mark("recording_tail_wait_start")
        if not pending.done.wait(_TAIL_WAIT_S):
            with self._lock:
                abandoned = self._pending_stop is pending
                if abandoned:
                    self._pending_stop = None
            if abandoned:
                timing.mark("recording_tail_timeout")
                logging.warning("recording_tail op=%s status=timeout; pending audio could not be retained",
                                timing.operation_id)
        timing.mark("recording_tail_wait_end")

    def _loop(self) -> None:
        """Read continuously, feeding the pre-roll and, while recording, the recording."""
        logging.info("Background audio capture thread started.")
        with self._lock:
            if self._recording:
                self._start_timing.mark("mic_thread_start")
        open_failures = 0
        while self._running:
            if not self._recording and self._idle_expired():
                logging.info("Stopping background audio capture due to Windows prewarm idle timeout.")
                self._running = False
                break
            with self._lock:
                timing = self._start_timing if self._recording and self._announce_audio else NO_TIMING
            try:
                stream = self._mic.open(timing)
            except Exception as e:
                open_failures += 1
                self._open_failed(e, open_failures)
                continue
            open_failures = 0
            self._fit_preroll()
            read_failed = False
            try:
                available = _read_available(stream)
                with self._lock:
                    self._read_pending = True
                    self._read_started_at = read_started = time.monotonic()
                data = stream.read(self._mic.chunk_size, exception_on_overflow=False)
                read_ended = time.monotonic()
                with self._lock:
                    previous, self._last_block_at = self._last_block_at, read_ended
                    self._read_started_at = None
                    recording = self._recording
                if previous is not None and read_ended - previous > _GAP_LOG_S:
                    # read_ms is time inside the driver; outside_read_ms is time in Python between reads.
                    logging.info("hotmic_gap gap_ms=%.0f read_ms=%.0f outside_read_ms=%.0f available_before=%s "
                                 "recording=%s", (read_ended - previous) * 1000, (read_ended - read_started) * 1000,
                                 max(0.0, read_started - previous) * 1000, available, recording)
                self._on_block(data)
                announce = False
                with self._lock:
                    self._preroll.append(data)
                    pending = self._pending_stop
                    if pending is None and self._recording and not self._paused:
                        self._frames.append(data)
                        announce, self._announce_audio = self._announce_audio, False
                    start_timing = self._start_timing
                if announce:
                    start_timing.mark("first_audio")
                    self._start_timing = NO_TIMING
                    if self._on_recording_audio:
                        self._on_recording_audio()
                if pending is not None:
                    self._retain_tail(stream, data, pending)
            except Exception as e:
                logging.warning(f"Background audio capture error: {e}")
                read_failed = True
                with self._lock:
                    if self._pending_stop is not None:
                        self._pending_stop.timing.mark("recording_tail_read_failed")
            finally:
                # The one place that releases a stop waiting for this read, whether it succeeded or not.
                with self._lock:
                    self._read_pending = False
                    self._read_started_at = None
                    pending, self._pending_stop = self._pending_stop, None
                if pending:
                    pending.done.set()
            if read_failed:
                self._mic.close()
                time.sleep(_READ_RETRY_S)
        self._mic.close()
        with self._lock:
            # The pre-roll must be the moment before the hotkey, never audio from before the stop.
            self._preroll.clear()
        logging.info("Background audio capture thread finished.")

    def _open_failed(self, error: Exception, failures: int) -> None:
        """Report a recording the microphone cannot serve, then pause before the next open attempt.

        Consecutive failures double the pause up to ``_OPEN_RETRY_MAX_S``; a stop or a starting
        recording cuts it short, so a microphone that is back is picked up without a long wait.
        """
        delay = min(_READ_RETRY_S * 2 ** (failures - 1), _OPEN_RETRY_MAX_S)
        logging.warning(f"Background audio capture could not open the microphone: {error}; "
                        f"next attempt in {delay:.1f}s")
        self._wake.clear()
        with self._lock:
            report = self._recording and not self._failure_reported
            if report:
                self._failure_reported = True
        if report and self._on_failure:
            self._on_failure()
        if self._running:
            self._wake.wait(delay)

    def _fit_preroll(self) -> None:
        """Size the pre-roll for the rate the stream really opened at; it may be the device's native rate.

        Blocks captured at another rate are dropped: audio of two rates cannot be joined.
        """
        samplerate = self._mic.samplerate
        if samplerate == self._preroll_samplerate:
            return
        with self._lock:
            self._preroll_samplerate = samplerate
            self._preroll = deque(maxlen=_preroll_blocks(samplerate, self._mic.chunk_size))

    def _retain_tail(self, stream: Any, data: bytes, pending: _PendingStop) -> None:
        """Append the stopped block plus already buffered samples, unless the stop timed out."""
        timing = pending.timing
        timing.mark("recording_tail_read_end")
        # Read only samples already buffered; never add a fixed post-recording sleep.
        buffered = b""
        try:
            available = stream.get_read_available()
            if available > 0:
                buffered = stream.read(available, exception_on_overflow=False)
        except Exception:
            timing.mark("recording_tail_drain_failed")
        with self._lock:
            saved = self._pending_stop is pending
            if saved:
                pending.frames.append(data)
                if buffered:
                    pending.frames.append(buffered)
                    self._preroll.append(buffered)
                timing.mark("recording_tail_saved")
        logging.info("recording_tail op=%s retained=%s pending_frames=%s buffered_frames=%s samplerate=%s",
                     timing.operation_id, saved, len(data) // 2, len(buffered) // 2, self._mic.samplerate)


def _ms(value: Optional[float]) -> str:
    return "none" if value is None else f"{value:.0f}"


def _read_available(stream: Any) -> int:
    """Frames the driver already holds before a read, or -1 when the stream cannot tell."""
    try:
        return int(stream.get_read_available())
    except Exception:
        return -1


class OnDemandCapture:
    """Open the microphone per recording and read it on a dedicated thread."""

    def __init__(self, mic: MicrophoneInput, *, on_block: Callable[[bytes], None],
                 on_failure: Callable[[], None],
                 on_recording_audio: Optional[Callable[[], None]] = None) -> None:
        """Bind the microphone, the level-meter callback and the failure handler.

        ``on_failure`` is called (reader thread) when the stream cannot be opened or breaks off mid-recording.
        ``on_recording_audio`` is called once per recording (reader thread) with the first block.
        """
        self._mic = mic
        self._on_block = on_block
        self._on_failure = on_failure
        self._on_recording_audio = on_recording_audio
        self._announce_audio = False
        self._recording = False
        self._paused = False
        self._frames: list[bytes] = []
        self._thread: Optional[threading.Thread] = None
        self._start_timing: OperationTiming = NO_TIMING

    @property
    def reading(self) -> bool:
        """Whether a reader thread still uses the microphone stream."""
        return bool(self._thread and self._thread.is_alive())

    def start_recording(self, timing: OperationTiming = NO_TIMING) -> None:
        """Start reading on a new thread; ``timing`` gets the phases up to the first block."""
        self._start_timing = timing
        self._frames = []
        self._announce_audio = True
        self._paused = False
        self._recording = True
        self._thread = threading.Thread(target=self._read, name="OnDemandCapture", daemon=True)
        self._thread.start()

    def restart_recording(self) -> None:
        """Discard the take so far; the reader keeps appending to the fresh list."""
        if self._recording:
            self._frames = []
            self._paused = False

    def set_paused(self, paused: bool) -> None:
        """While paused, the reader drops its blocks; the audio before and after the pause is kept."""
        self._paused = paused

    def stop_recording(self, _timing: OperationTiming) -> Callable[[], list[bytes]]:
        """Stop now; the returned function waits for the reader and yields the audio."""
        self._recording = False

        def collect() -> list[bytes]:
            self._join()
            return list(self._frames)
        return collect

    def cancel_recording(self) -> None:
        """Stop and wait for the reader."""
        self._recording = False
        self._join()

    def _join(self) -> None:
        """Wait for the reader thread to finish its last read, at most ``_JOIN_WAIT_S`` (GUI thread)."""
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=_JOIN_WAIT_S)
            if self._thread.is_alive():
                logging.warning(f"Audio recording thread did not stop within {_JOIN_WAIT_S}s; "
                                "using the audio read so far.")

    def _read(self) -> None:
        """Read blocks until the recording stops."""
        logging.info("Audio recording thread started (PyAudio).")
        timing = self._start_timing
        timing.mark("mic_thread_start")
        try:
            stream = self._mic.open(timing)
        except Exception as e:
            logging.error(f"Could not open audio input stream: {e}")
            self._recording = False
            self._on_failure()
            return
        if self._mic.device_name:
            logging.info(
                f"Recording from input device '{self._mic.device_name}' "
                f"(index={self._mic.device_index}, rate={self._mic.samplerate} Hz)."
            )
        timing.mark("first_read_start")
        broke_off = False
        while self._recording:
            try:
                data = stream.read(self._mic.chunk_size, exception_on_overflow=False)
            except Exception as e:
                logging.error(f"Error while reading audio stream: {e}")
                broke_off = self._recording
                break
            self._on_block(data)
            if self._paused:
                continue
            self._frames.append(data)
            if self._announce_audio:
                self._announce_audio = False
                timing.mark("first_audio")
                if self._on_recording_audio:
                    self._on_recording_audio()
        self._mic.close()
        logging.info("Audio recording thread finished.")
        if broke_off:
            self._on_failure()
