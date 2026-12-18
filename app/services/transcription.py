"""One transcription request: prepare the upload (format, compression, extraction) and send it.

Runs on a worker thread; progress phases and user-facing errors are reported through the
caller's callbacks and translation lookup, so this module needs no Qt.
"""

from __future__ import annotations

import logging
import os
import queue
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import httpx

from app.audio.aac_encoder import available_aac_bitrates, encode_wav_to_aac
from app.core import audio_formats
from app.core.api_keys import GroqKeyPool, auth_headers
from app.core.models import transcription_form_fields
from app.core.rephrase_routing import usable_transcript
from app.core.textutil import clean_model_name
from app.core.timing import OperationTiming
from app.services import ffmpeg, transcription_diagnostics
from app.services.http_transport import request
from app.services.net import api_error_details, record_groq_rate_limit

Translate = Callable[..., str]
#: Text of a response and its decoded JSON body.
_Parsed = Tuple[str, Dict[str, Any]]

#: Recording formats a retained microphone WAV can be uploaded as.
RECORDING_FORMATS = ("wav", "aac")
#: Modes of the second transcription that is compared with the first (besides "off").
SECOND_PASS_MODES = ("doubtful", "always")
#: Upload budget for the send timeout: a pessimistic ~64 KB/s uplink, 30 s floor, 10 min cap.
_UPLINK_BYTES_PER_S = 64 * 1024
_SEND_TIMEOUT_RANGE_S = (30.0, 600.0)
#: The server may need a while to transcribe long audio.
_READ_TIMEOUT_S = 300.0

# Hedging thresholds. "Upload finished" means the body was handed to the OS send buffer, so a
# small upload counts as finished at once and a stall then shows up as a missing response.
#: A second attempt starts when the upload is not finished after this long, or after the time
#: the upload size needs at the given rate (long recordings) ...
_HEDGE_UPLOAD_MIN_S = 0.5
_HEDGE_UPLOAD_BYTES_PER_S = 1.5 * 1024 * 1024
#: ... or when no response byte arrives within the configured wait after the upload finished (plus
#: some time per uploaded MB, because the server transcribes longer audio for longer).
DEFAULT_HEDGE_RESPONSE_WAIT_S = 1.0
_HEDGE_RESPONSE_S_PER_MB = 0.5


class TranscriptionError(Exception):
    """A failure whose (already translated) message is shown to the user as-is."""


class _RateLimited(TranscriptionError):
    """Groq rejected an upload that can be retried with another rotating key."""


@dataclass(frozen=True)
class TranscriptionRequest:
    """Everything one request needs, snapshotted on the GUI thread.

    ``recording_format`` is set for retained microphone recordings ("wav"/"aac"); picked
    files leave it None and keep video extraction and oversized-file compression, which
    use the resolved ``ffmpeg_path``. Recordings resolve ``ffmpeg_setting`` only when they
    exceed ``max_upload_bytes``, so ordinary recordings never pay for the lookup.
    """

    api_key: str = field(repr=False)
    api_endpoint: str
    audio_path: str
    prompt: str
    model: str
    language: str
    temperature: float
    proxies: Optional[Dict[str, str]] = None
    ffmpeg_path: Optional[str] = None
    max_upload_bytes: int = 24 * 1024 * 1024
    min_bitrate_kbps: int = 80
    recording_format: Optional[str] = None
    recording_bitrate_kbps: int = 64
    ffmpeg_setting: str = ""
    #: Key for a parallel second attempt over a fresh connection when the first one stalls
    #: (the next Groq key when rotation is on, else the same key, "" for a keyless endpoint);
    #: None disables hedging.
    hedge_api_key: Optional[str] = field(default=None, repr=False)
    #: Seconds without a response byte after the upload before the second attempt starts (plus 0.5 s per MB).
    hedge_response_wait_s: float = DEFAULT_HEDGE_RESPONSE_WAIT_S
    #: Log the confidence details (log-probabilities) where the model offers them.
    diagnostics: bool = False
    #: Second transcription with ``second_pass_prompt`` (empty = no prompt): "off"; "doubtful" sends it
    #: only after an empty result or one below ``second_pass_threshold``; "always" sends it in parallel.
    #: The first result is kept unless it is doubtful and the second one is more confident.
    second_pass: str = "off"
    second_pass_threshold: float = -0.5
    second_pass_prompt: str = ""
    #: Key for the second transcription (the next Groq key when rotation is on); None = ``api_key``.
    second_pass_api_key: Optional[str] = field(default=None, repr=False)
    #: The endpoint is the local engine, which may still be starting: wait up to this long for it
    #: to be ready before sending (0 = send at once).
    local_engine_wait_s: float = 0.0
    #: Translated reason why the local engine cannot transcribe; the request fails with it at once.
    local_engine_error: str = ""
    #: Present only for opted-in Groq transcription. The set of credentials is fixed at dispatch.
    groq_pool: Optional[GroqKeyPool] = field(default=None, repr=False)

    @property
    def wants_details(self) -> bool:
        """Whether the response must carry confidence details (for the log or the second transcription)."""
        return self.diagnostics or self.second_pass in SECOND_PASS_MODES


@dataclass(frozen=True)
class _Upload:
    """The file that is actually sent; ``temp`` is deleted afterwards (the source never is)."""

    path: str
    temp: Optional[str]
    size: int


class UploadThread(threading.Thread):
    """A hedge or quality pass may outlive its coordinator and keep the transport busy."""

    source: str = ""

    @classmethod
    def active(cls, source: Optional[str] = None) -> bool:
        """Check for a running attempt, optionally restricted to one source."""
        return any(isinstance(thread, cls) and (source is None or thread.source == source) for thread in threading.enumerate())


class _TempUpload:
    """A temporary upload read by one or more requests; the last one to finish removes it."""

    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self._readers = 1
        self._lock = threading.Lock()

    def add_reader(self) -> None:
        """Another request is about to read the file."""
        with self._lock:
            self._readers += 1

    def release(self) -> None:
        """One request is done with the file; nothing happens for a source file (no temp)."""
        with self._lock:
            self._readers -= 1
            last = self._readers == 0
        if last and self.path:
            _remove(self.path)


#: An attempt's (text, details), or the exception it ended with.
_Outcome = Tuple[Optional[Tuple[str, Optional[Dict[str, Any]]]], Optional[Exception]]


def transcribe(
    req: TranscriptionRequest,
    timing: OperationTiming,
    tr: Translate,
    *,
    on_compressing: Callable[[str], None],
    on_transcribing: Callable[[], None],
    on_diagnostics: Optional[Callable[[Dict[str, Any]], None]] = None,
    on_engine_loading: Optional[Callable[[], None]] = None,
    on_splitting: Optional[Callable[[str, int], None]] = None,
    on_part: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Upload ``req.audio_path`` and return the transcription text.

    ``on_engine_loading`` is called once if the local engine is not ready yet (model loading);
    ``on_transcribing`` follows once it is.

    A picked file too long for one upload even at the minimum bitrate is split at pauses
    (``on_splitting`` hears the file name and the number of parts). The parts are transcribed one
    after another, ``on_part`` hearing (part, parts) before each, and their texts are joined.

    With ``req.diagnostics``, the response's confidence details are logged. ``req.second_pass``
    adds a second transcription (see there). The details of the returned text go to
    ``on_diagnostics`` first (single uploads only).

    Raises:
        TranscriptionError: For conditions with a translated, user-facing explanation.
    """
    if req.local_engine_error:
        raise TranscriptionError(req.local_engine_error)
    temps: List[_TempUpload] = []
    results: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    try:
        with timing.span("upload_prepare"):
            uploads = (
                [_prepare_recording(req, timing, tr, on_compressing)]
                if req.recording_format is not None
                else _prepare_file(req, on_compressing, on_splitting)
            )
        # Owned right away, so a failed wait for the local engine removes them too.
        temps = [_TempUpload(upload.temp) for upload in uploads]
        if req.local_engine_wait_s > 0:
            with timing.span("local_engine_wait"):
                if _wait_for_local_engine(req, tr, on_engine_loading):
                    on_transcribing()
        for number, (upload, temp) in enumerate(zip(uploads, temps), start=1):
            # Pre-processing (extraction, compression or splitting) is done: this upload begins.
            if len(uploads) > 1 and on_part is not None:
                on_part(number, len(uploads))
            elif upload.temp is not None:
                on_transcribing()
            results.append(_transcribe_upload(req, upload, temp, timing, tr))
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, RuntimeError) as error:
        logging.warning("transcription_failed op=%s error=%s", timing.operation_id, type(error).__name__)
        detail = str(error)[:1200] or type(error).__name__
        raise TranscriptionError(tr("transcription_worker_error", error=detail)) from error
    finally:
        # Remove only the temporary uploads; the original recording/file stays for retries.
        for temp in temps:
            temp.release()
    averages = [average for average in (_average_logprob(details) for _text, details in results) if average is not None]
    if averages:
        timing.notes["avg_logprob"] = sum(averages) / len(averages)
    if req.diagnostics:
        for _text, details in results:
            _log_diagnostics(details, timing)
    if len(results) > 1:
        return _join_parts([text for text, _details in results], req.prompt)
    text, details = results[0]
    if details is not None and on_diagnostics is not None:
        on_diagnostics(details)
    return text


def _transcribe_upload(
    req: TranscriptionRequest, upload: _Upload, temp: _TempUpload, timing: OperationTiming, tr: Translate
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Send one upload, with the configured second transcription; its text and confidence details."""
    if req.second_pass == "always":
        # The parallel second transcription may still be sending the file after a confident first
        # result returns, so the temporary upload is removed by whichever request finishes last.
        temp.add_reader()
        return _transcribe_twice(req, upload, timing, tr, temp.release)
    text, payload = _send(req, upload, timing, tr)
    details = _details(payload, timing) if req.wants_details else None
    if req.second_pass == "doubtful" and _doubtful(req, text, details):
        text, details = _choose(req, timing, text, details, _second_pass(req, upload, timing, tr))
    return text, details


def _join_parts(texts: List[str], prompt: str) -> str:
    """The texts of a split file's parts as one transcript; the cuts sit in pauses, so a space joins them.

    A part without speech (empty, or only the echoed prompt) is left out, as a single upload would be.
    """
    usable = [usable_transcript(text, prompt) for text in texts]
    return " ".join(text.strip() for text in usable if text and text.strip())


def _wait_for_local_engine(req: TranscriptionRequest, tr: Translate, on_loading: Optional[Callable[[], None]] = None) -> bool:
    """Block until the local engine reports "ready"; still not ready at the deadline is a user-facing error.

    The engine may have been started for this very recording (on demand, after an idle unload,
    or just selected as the provider), so connection errors count as "still starting". A
    "downloading" engine is waited for as well: at each start it checks its model files, which
    takes seconds when they are complete; only a download still running at the deadline fails.
    ``on_loading`` is called when the first answer is not "ready". Returns whether it had to wait.
    """
    health_url = req.api_endpoint.split("/v1/", 1)[0] + "/health"
    deadline = time.monotonic() + req.local_engine_wait_s
    status = "starting"
    waited = False
    while True:
        try:
            response = request("GET", health_url, stage="local_engine_health", timeout=(2.0, 5.0))
            body = response.json() if response.status_code == 200 else {}
            status = str(body.get("status", "starting")) if isinstance(body, dict) else "starting"
        except (httpx.HTTPError, ValueError):
            status = "starting"
        if status not in ("ready", "starting", "downloading", "loading", "error"):
            status = "unknown"
        if status == "ready":
            return waited
        if not waited and on_loading is not None:
            on_loading()
        waited = True
        if time.monotonic() >= deadline and status == "downloading":
            raise TranscriptionError(tr("local_engine_downloading_error"))
        if time.monotonic() >= deadline:
            raise TranscriptionError(tr("local_engine_not_ready_error", status=status))
        time.sleep(0.25)


def _average_logprob(details: Optional[Dict[str, Any]]) -> Optional[float]:
    value = details["summary"].get("avg_logprob") if details else None
    return value if isinstance(value, (int, float)) else None


def _doubtful(req: TranscriptionRequest, text: str, details: Optional[Dict[str, Any]]) -> bool:
    """Empty, or less confident than the configured threshold.

    A response without confidence data is never doubtful: no details at all, or an average of
    exactly 0, which servers without log-probabilities report as a placeholder.
    """
    average = _average_logprob(details)
    if details is None or average == 0.0:
        return False
    return usable_transcript(text, req.prompt) is None or (average is not None and average < req.second_pass_threshold)


def _second_pass(req: TranscriptionRequest, upload: _Upload, timing: OperationTiming, tr: Translate) -> _Outcome:
    """Send the second transcription; it has its own timing (and no hedge), so the first one's stays clean."""
    second_timing = OperationTiming("second_pass")
    timing.mark("transcription_second_pass_start")
    logging.info(
        "transcription_second_pass op=%s started mode=%s second_op=%s", timing.operation_id, req.second_pass, second_timing.operation_id
    )
    second = replace(req, prompt=req.second_pass_prompt, api_key=req.second_pass_api_key or req.api_key, hedge_api_key=None)
    try:
        text, payload = _send(second, upload, second_timing, tr)
        details = _details(payload, timing)
        logging.info(
            "transcription_second_pass op=%s finished avg_logprob=%s words=%s",
            timing.operation_id,
            _average_logprob(details),
            len(text.split()),
        )
    except Exception as error:
        second_timing.finish("transcription_failed")
        logging.warning("transcription_second_pass op=%s failed error=%s", timing.operation_id, type(error).__name__)
        return None, error
    second_timing.finish("ok")
    return (text, details), None


def _details(payload: Dict[str, Any], timing: OperationTiming) -> Optional[Dict[str, Any]]:
    """Confidence details of a response; odd fields (custom servers) mean no details, never a failed result."""
    try:
        return transcription_diagnostics.extract(payload)
    except Exception as error:
        logging.warning("transcription_diagnostics op=%s unreadable details error=%r", timing.operation_id, type(error).__name__)
        return None


def _transcribe_twice(
    req: TranscriptionRequest, upload: _Upload, timing: OperationTiming, tr: Translate, on_second_done: Callable[[], None]
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Send both transcriptions at once; wait for the second only when the first is doubtful or fails.

    ``on_second_done`` runs on the second request's thread once it no longer reads the upload.
    """
    second: "queue.SimpleQueue[_Outcome]" = queue.SimpleQueue()

    def run_second() -> None:
        outcome: _Outcome = (None, RuntimeError("the second transcription ended unexpectedly"))
        try:
            outcome = _second_pass(req, upload, timing, tr)
        finally:
            on_second_done()
            # The first request may wait for this queue: it gets an outcome, whatever happened here.
            second.put(outcome)

    reader = UploadThread(target=run_second, name="TranscriptionSecondPass", daemon=True)
    reader.source = upload.path
    try:
        reader.start()
    except RuntimeError:
        on_second_done()
        raise
    try:
        text, payload = _send(req, upload, timing, tr)
    except Exception as error:
        result, _second_error = second.get()
        if result is None or usable_transcript(result[0], req.second_pass_prompt) is None:
            raise
        logging.info(
            "transcription_second_pass op=%s chosen=second reason=first_failed error=%s", timing.operation_id, type(error).__name__
        )
        timing.notes["second_pass"] = "second"
        info: Dict[str, Any] = {
            "mode": req.second_pass,
            "prompt": req.second_pass_prompt,
            "chosen": "second",
            "first": {"error": type(error).__name__},
            "second": _side(*result),
        }
        return result[0], {**(result[1] or _NO_DETAILS), "second_pass": info}
    details = _details(payload, timing)
    if not _doubtful(req, text, details):
        # Confident: deliver now; the second request finishes (and is logged) in the background.
        logging.info(
            "transcription_second_pass op=%s chosen=first reason=confident avg_logprob=%s threshold=%s",
            timing.operation_id,
            _average_logprob(details),
            req.second_pass_threshold,
        )
        timing.notes["second_pass"] = "first"
        info = {
            "mode": req.second_pass,
            "threshold": req.second_pass_threshold,
            "prompt": req.second_pass_prompt,
            "chosen": "first",
            "first": _side(text, details),
            "second": "not awaited",
        }
        return text, {**(details or _NO_DETAILS), "second_pass": info}
    return _choose(req, timing, text, details, second.get())


_NO_DETAILS: Dict[str, Any] = {"summary": {}, "segments": [], "words": []}
#: Whisper's own silence rule: a segment this likely to hold no speech is probably invented text.
_NO_SPEECH_LIMIT = 0.6


def _side(text: str, details: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {"text": text, "summary": details["summary"] if details else None}


def _choose(
    req: TranscriptionRequest, timing: OperationTiming, text: str, details: Optional[Dict[str, Any]], outcome: _Outcome
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Pick between a doubtful first result and the second one; the details carry a ``second_pass`` entry.

    An empty first result loses only to a second text that is confident itself and not likely
    silence: without speech, Whisper tends to invent a phrase ("Untertitel im Auftrag des ZDF"),
    and that must not be typed. Otherwise the higher average log-probability wins. A failed
    second request, or one that only echoes its prompt, keeps the first result.
    """
    result, error = outcome
    first_average = _average_logprob(details)
    info: Dict[str, Any] = {
        "mode": req.second_pass,
        "threshold": req.second_pass_threshold,
        "prompt": req.second_pass_prompt,
        "first": _side(text, details),
    }
    if result is None:
        info.update(chosen="first", error=type(error).__name__)
        timing.notes["second_pass"] = "failed"
        logging.info("transcription_second_pass op=%s chosen=first reason=second_failed", timing.operation_id)
        return text, {**(details or _NO_DETAILS), "second_pass": info}
    second_text, second_details = result
    second_average = _average_logprob(second_details)
    info["second"] = _side(second_text, second_details)
    if usable_transcript(second_text, req.second_pass_prompt) is None:
        better = False
    elif usable_transcript(text, req.prompt) is None:
        no_speech = second_details["summary"].get("max_no_speech_prob") if second_details else None
        better = (
            second_average is not None
            and second_average >= req.second_pass_threshold
            and not (isinstance(no_speech, (int, float)) and no_speech >= _NO_SPEECH_LIMIT)
        )
    else:
        better = first_average is None or (second_average is not None and second_average > first_average)
    info["chosen"] = "second" if better else "first"
    timing.notes["second_pass"] = info["chosen"]
    logging.info(
        "transcription_second_pass op=%s chosen=%s reason=first_doubtful first_avg_logprob=%s "
        "second_avg_logprob=%s threshold=%s first_empty=%s",
        timing.operation_id,
        info["chosen"],
        first_average,
        second_average,
        req.second_pass_threshold,
        not text.strip(),
    )
    chosen_text, chosen_details = (second_text, second_details) if better else (text, details)
    return chosen_text, {**(chosen_details or _NO_DETAILS), "second_pass": info}


def _log_diagnostics(details: Optional[Dict[str, Any]], timing: OperationTiming) -> None:
    """Log numeric confidence metrics only."""
    if details is None:
        logging.info("transcription_diagnostics op=%s available=false", timing.operation_id)
        return
    logging.info("transcription_diagnostics op=%s %s", timing.operation_id, transcription_diagnostics.summary_line(details))


def _remove(path: str) -> None:
    """Best-effort deletion of a temporary upload."""
    try:
        os.remove(path)
    except OSError as cleanup_err:
        logging.debug("temp_cleanup_failed error=%s", type(cleanup_err).__name__)


def _prepare_recording(req: TranscriptionRequest, timing: OperationTiming, tr: Translate, on_compressing: Callable[[str], None]) -> _Upload:
    """Upload a retained WAV as-is or as AAC; compress it with ffmpeg only above the limit."""
    if req.recording_format not in RECORDING_FORMATS:
        raise TranscriptionError(tr("recording_format_unsupported"))
    source_size = os.path.getsize(req.audio_path)
    if source_size == 0:
        raise TranscriptionError(tr("recording_file_empty"))
    recording_format = req.recording_format
    if recording_format == "aac" and req.recording_bitrate_kbps not in available_aac_bitrates():
        # PyAV is optional (e.g. a macOS build without it): degrade to WAV instead of failing.
        logging.warning("recording_upload op=%s aac_unavailable=true; uploading WAV", timing.operation_id)
        recording_format = "wav"

    upload = _Upload(req.audio_path, None, source_size)
    if recording_format == "aac":
        descriptor, temp = tempfile.mkstemp(prefix="whispertyper_upload_", suffix=".m4a")
        os.close(descriptor)
        try:
            with timing.span("audio_encode"):
                encode_wav_to_aac(req.audio_path, temp, req.recording_bitrate_kbps)
            upload = _Upload(temp, temp, os.path.getsize(temp))
        except BaseException:
            _remove(temp)
            raise
    if upload.size == 0:
        if upload.temp:
            _remove(upload.temp)
        raise TranscriptionError(tr("recording_encode_empty"))
    logging.info(
        "recording_upload op=%s format=%s bitrate_kbps=%s source_bytes=%s upload_bytes=%s",
        timing.operation_id,
        recording_format,
        req.recording_bitrate_kbps if recording_format == "aac" else "pcm",
        source_size,
        upload.size,
    )
    if upload.size <= req.max_upload_bytes:
        return upload

    # Long recording: shrink it like a picked file, from the retained WAV (not the AAC).
    ffmpeg_path = ffmpeg.resolve_ffmpeg(req.ffmpeg_setting)
    if upload.temp:
        _remove(upload.temp)
    if not ffmpeg_path:
        raise TranscriptionError(tr("recording_upload_too_large"))
    on_compressing(os.path.basename(req.audio_path))
    with timing.span("audio_compress"):
        compressed, compressed_temp = ffmpeg.prepare_upload(
            ffmpeg_path, req.audio_path, transcode_source=False, max_bytes=req.max_upload_bytes, min_bitrate_kbps=req.min_bitrate_kbps
        )
    size = os.path.getsize(compressed)
    logging.info("recording_upload op=%s compressed=ffmpeg upload_bytes=%s", timing.operation_id, size)
    return _Upload(compressed, compressed_temp, size)


def _prepare_file(
    req: TranscriptionRequest, on_compressing: Callable[[str], None], on_splitting: Optional[Callable[[str, int], None]]
) -> List[_Upload]:
    """Picked files: extract a video's audio, convert rejected audio formats, compress or split above the limit."""
    transcode = bool(req.ffmpeg_path) and audio_formats.is_transcoded(req.audio_path)
    parts = ffmpeg.upload_parts(
        req.ffmpeg_path, req.audio_path, transcode_source=transcode, max_bytes=req.max_upload_bytes, min_bitrate_kbps=req.min_bitrate_kbps
    )
    if req.ffmpeg_path and parts > 1:
        if on_splitting is not None:
            on_splitting(os.path.basename(req.audio_path), parts)
        paths = ffmpeg.split_upload(
            req.ffmpeg_path, req.audio_path, parts=parts, max_bytes=req.max_upload_bytes, min_bitrate_kbps=req.min_bitrate_kbps
        )
        return [_Upload(path, path, _file_size(path)) for path in paths]
    if not transcode and _file_size(req.audio_path) > req.max_upload_bytes:
        on_compressing(os.path.basename(req.audio_path))
    path, temp = ffmpeg.prepare_upload(
        req.ffmpeg_path,
        req.audio_path,
        transcode_source=transcode,
        max_bytes=req.max_upload_bytes,
        min_bitrate_kbps=req.min_bitrate_kbps,
    )
    return [_Upload(path, temp, _file_size(path))]


def _file_size(path: str) -> int:
    """Size in bytes, or 0 when the file cannot be read."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _timeouts(upload_size: int) -> Tuple[float, float]:
    """(send, read) timeouts; the send budget covers connecting and uploading the body."""
    low, high = _SEND_TIMEOUT_RANGE_S
    return min(high, max(low, upload_size / _UPLINK_BYTES_PER_S)), _READ_TIMEOUT_S


def _send(req: TranscriptionRequest, upload: _Upload, timing: OperationTiming, tr: Translate) -> _Parsed:
    """Retry only a rate-limited upload, once per remaining key, without repeating preparation."""
    keys = iter(req.groq_pool.candidates(req.api_key) if req.groq_pool else (req.api_key,))
    primary = next(keys)
    if primary != req.api_key:
        req = replace(req, api_key=primary)
    while True:
        try:
            return _send_once(req, upload, timing, tr, keys)
        except _RateLimited:
            key = next(keys, None)
            if key is None:
                raise
            logging.info("transcription_key_retry op=%s status=429", timing.operation_id)
            req = replace(req, api_key=key, hedge_api_key=None)


def _send_once(req: TranscriptionRequest, upload: _Upload, timing: OperationTiming, tr: Translate, keys: Iterator[str]) -> _Parsed:
    """POST the multipart request and return the transcription text with the response body."""
    model = clean_model_name(req.model)
    data = transcription_form_fields(model, req.prompt, req.temperature, req.language.lower() if req.language else "", req.wants_details)
    send_timeout, read_timeout = _timeouts(upload.size)
    content_type = audio_formats.upload_content_type(upload.path)
    filename = audio_formats.upload_filename(upload.path)
    # Hedging buffers the upload. Large custom-provider files keep streaming from disk.
    if req.hedge_api_key is not None and upload.size <= 100 * 1024 * 1024:
        return _send_hedged(req, upload, timing, tr, data, filename, content_type, (send_timeout, read_timeout), keys)
    with open(upload.path, "rb") as audio_file:
        files = {"file": (filename, audio_file, content_type)}
        logging.debug(
            f"Sending POST request to API with file {files['file'][0]} "
            f"({upload.size / (1024 * 1024):.1f} MB, send timeout {send_timeout:.0f}s)"
        )
        timing.mark("transcription_request_start")
        response = request(
            "POST",
            req.api_endpoint,
            timing=timing,
            stage="transcription",
            headers=auth_headers(req.api_key),
            files=files,
            data=data,
            proxies=req.proxies,
            timeout=(send_timeout, read_timeout),
        )
    # Intermediate 429s must not end the measured request.
    if response.status_code != HTTPStatus.TOO_MANY_REQUESTS or req.groq_pool is None:
        timing.mark("transcription_response_received")
    transcription, payload = _parse(response, tr, timing, req.groq_pool, req.api_key)
    timing.mark("transcription_response_parsed")
    return transcription, payload


def _parse(response: httpx.Response, tr: Translate, timing: OperationTiming, pool: GroqKeyPool | None, api_key: str) -> _Parsed:
    """The text and JSON body of a complete response; any non-200 status is a user-facing error."""
    if response.status_code != 200:
        logging.warning("transcription_failed op=%s status=%s", timing.operation_id, response.status_code)
        message = tr("transcription_api_error", status=response.status_code, details=api_error_details(response))
        if record_groq_rate_limit(response, pool, api_key):
            raise _RateLimited(message)
        raise TranscriptionError(message)
    payload = response.json()
    if not isinstance(payload, dict) or "text" not in payload or not isinstance(payload["text"], (str, type(None))):
        raise TranscriptionError(tr("transcription_api_error", status=response.status_code, details=api_error_details(response)))
    # A server may send "text": null; the rest of the pipeline works with strings.
    text = payload.get("text")
    return (text if isinstance(text, str) else ""), payload


def hedge_thresholds(
    upload_bytes: int, response_wait_s: float = DEFAULT_HEDGE_RESPONSE_WAIT_S, audio_bytes: Optional[int] = None
) -> Tuple[float, float]:
    """(upload budget, response wait after the upload) before a second attempt starts, in seconds.

    The server's time grows with the audio's length, so the response wait scales with
    ``audio_bytes`` (the retained WAV of a recording uploaded as compressed AAC), else the upload.
    """
    megabytes = (upload_bytes if audio_bytes is None else max(upload_bytes, audio_bytes)) / (1024 * 1024)
    return (max(_HEDGE_UPLOAD_MIN_S, upload_bytes / _HEDGE_UPLOAD_BYTES_PER_S), response_wait_s + megabytes * _HEDGE_RESPONSE_S_PER_MB)


def _send_hedged(
    req: TranscriptionRequest,
    upload: _Upload,
    timing: OperationTiming,
    tr: Translate,
    data: Dict[str, object],
    filename: str,
    content_type: str,
    timeouts: Tuple[float, float],
    keys: Iterator[str],
) -> _Parsed:
    """Send like ``_send``; if the upload or the response stalls, race a second attempt.

    The second attempt uses ``req.hedge_api_key`` over a fresh connection, so a pooled connection
    stuck in TCP retransmission backoff cannot hold it up. The first successful response wins;
    the other attempt finishes in the background and is discarded. A failure that arrives before
    any stall is reported as without hedging.
    """
    with open(upload.path, "rb") as audio_file:
        body = audio_file.read()  # Each attempt sends this buffer; no file handle is shared.
    results: "queue.SimpleQueue[Tuple[int, Optional[_Parsed], Optional[Exception]]]" = queue.SimpleQueue()
    uploaded, answered, hedged = threading.Event(), threading.Event(), threading.Event()
    uploaded_at: List[float] = []
    finished_ms: Dict[int, float] = {}

    def watch(phase: str) -> None:
        """Progress of the first attempt, reported from its transport thread."""
        if phase == "request_sent" and not uploaded.is_set():
            uploaded_at.append(time.monotonic())
            uploaded.set()
        elif phase == "first_byte":
            answered.set()

    def attempt(index: int, api_key: str, stage: str, fresh: bool) -> None:
        """One POST; its outcome goes to the coordinator instead of being raised here."""
        try:
            response = request(
                "POST",
                req.api_endpoint,
                timing=timing,
                stage=stage,
                headers=auth_headers(api_key),
                files={"file": (filename, body, content_type)},
                data=data,
                proxies=req.proxies,
                timeout=timeouts,
                fresh_connection=fresh,
                on_phase=watch if index == 1 else None,
            )
            parsed = _parse(response, tr, timing, req.groq_pool, api_key)
            outcome: Tuple[int, Optional[_Parsed], Optional[Exception]] = (index, parsed, None)
        except Exception as error:
            outcome = (index, None, error)
        finished_ms[index] = (time.monotonic() - started) * 1000
        if hedged.is_set():
            # Every attempt of a hedged request reports its own end, the discarded one included.
            logging.info(
                "transcription_hedge op=%s attempt=%s finished_ms=%.0f outcome=%s",
                timing.operation_id,
                index,
                finished_ms[index],
                "ok" if outcome[2] is None else type(outcome[2]).__name__,
            )
        results.put(outcome)

    def launch(index: int, api_key: str, stage: str, fresh: bool) -> None:
        UploadThread(target=attempt, args=(index, api_key, stage, fresh), name=f"TranscriptionAttempt{index}", daemon=True).start()

    audio_bytes = _file_size(req.audio_path) if req.recording_format is not None else None
    upload_budget, response_wait = hedge_thresholds(upload.size, req.hedge_response_wait_s, audio_bytes)
    timing.mark("transcription_request_start")
    started = time.monotonic()
    launch(1, req.api_key, "transcription", False)
    trigger = ""
    while not trigger:
        if answered.is_set():
            remaining: Optional[float] = None  # The response is arriving: nothing to hedge against.
        elif uploaded.is_set():
            remaining = max(0.0, uploaded_at[0] + response_wait - time.monotonic())
        else:
            remaining = max(0.0, started + upload_budget - time.monotonic())
        try:
            _index, parsed, error = results.get(timeout=remaining)
        except queue.Empty:
            # Hedge only once the deadline of the current phase has passed; an upload that finished
            # while waiting starts the response deadline instead.
            now = time.monotonic()
            if answered.is_set():
                continue
            if uploaded.is_set():
                if now >= uploaded_at[0] + response_wait:
                    trigger = "response"
            elif now >= started + upload_budget:
                trigger = "upload"
            continue
        return _finish(timing, parsed, error, winner=1, trigger="")
    try:
        # The first attempt may have answered right at the deadline: then no second request is paid for.
        _index, parsed, error = results.get_nowait()
    except queue.Empty:
        pass
    else:
        return _finish(timing, parsed, error, winner=1, trigger="")

    hedged.set()
    timing.mark("transcription_hedge_started")
    logging.info(
        "transcription_hedge op=%s started trigger=%s after_ms=%.0f upload_bytes=%s fresh_connection=true",
        timing.operation_id,
        trigger,
        (time.monotonic() - started) * 1000,
        upload.size,
    )
    # Consume the backup only when launched. A fast 429 leaves it available for a retry.
    hedge_key = next(keys, req.api_key) if req.groq_pool else req.hedge_api_key or req.api_key
    launch(2, hedge_key, "transcription_hedge", True)
    errors: List[Exception] = []
    for _ in range(2):
        index, parsed, error = results.get()
        if error is None:
            return _finish(timing, parsed, None, winner=index, trigger=trigger, winner_ms=finished_ms.get(index))
        errors.append(error)
    logging.info("transcription_hedge op=%s trigger=%s winner=none", timing.operation_id, trigger)
    # Only two rate limits justify another upload. Preserve any other failure.
    raise next((error for error in errors if not isinstance(error, _RateLimited)), errors[0])


def _finish(
    timing: OperationTiming,
    parsed: Optional[_Parsed],
    error: Optional[Exception],
    winner: int,
    trigger: str,
    winner_ms: Optional[float] = None,
) -> _Parsed:
    """Complete the operation with the winning attempt's outcome (``trigger`` empty: no hedge ran)."""
    if error is not None:
        raise error
    timing.mark("transcription_response_received")
    if trigger:
        timing.notes["hedge_winner"] = winner
        timing.mark(f"transcription_hedge_won_{winner}")
        logging.info(
            "transcription_hedge op=%s trigger=%s winner=%s winner_ms=%s",
            timing.operation_id,
            trigger,
            winner,
            "?" if winner_ms is None else f"{winner_ms:.0f}",
        )
    transcription, payload = parsed or ("", {})
    timing.mark("transcription_response_parsed")
    return transcription, payload
