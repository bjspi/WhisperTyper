"""Transcription and rephrasing requests: worker orchestration, routing and result delivery.

Each in-flight request carries its own ``output_mode`` ("insert" types the result into the
focused field, "clipboard" copies it) through the signal chain, so concurrent requests
(e.g. a hotkey recording while a file transcription runs) can never clobber each other's
delivery mode.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

import copykitten
from PyQt6.QtCore import QTimer

from app.context import AppContext
from app.controllers.local_engine import READY_WAIT_S, LocalEngineController
from app.controllers.text_output import TextOutput
from app.controllers.warmup import WarmupScheduler
from app.controllers.workers import WorkerThreads
from app.core.api_keys import (
    LOCAL_PROVIDER,
    PROVIDER_NAMES,
    provider_for_url,
    provider_label,
    rephrasing_configured,
    same_transcription_keys,
    selected_api_key,
    transcription_configured,
    transcription_provider_ready,
)
from app.core.audio_formats import is_video_file, needs_audio_normalization
from app.core.constants import LANGUAGES
from app.core.expert_mode import expert_mode_shown
from app.core.models import LOCAL_TRANSCRIPTION_MODEL, transcription_form_fields
from app.core.prompts import auto_apply_prompt, instruction_entry
from app.core.rephrase_routing import RephrasePlan, plan_rephrase, usable_transcript
from app.core.replacements import ReplacementError, Replacements
from app.core.textutil import shorten
from app.core.timing import NO_TIMING, OperationTiming
from app.services.net import proxies_for
from app.services.rephrasing_worker import RephrasingWorker
from app.services.transcription import TranscriptionRequest, UploadThread
from app.services.transcription_requests import TranscriptionTarget, build_request, configured_target
from app.services.transcription_worker import TranscriptionWorker
from app.ui import message_dialog
from app.ui.durations import (
    BALLOON_CONFIRM_MS,
    BALLOON_ERROR_MS,
    BALLOON_INFO_MS,
    BALLOON_NOTICE_MS,
    BALLOON_SHORT_MS,
    BALLOON_WARNING_MS,
)

#: The result note turns yellow below this share of the quality fallback threshold (-0.35 at -0.5).
_WARN_SHARE = 0.7
#: How many delivered transcriptions the tray menu offers again.
_HISTORY_SIZE = 10


def _export_endpoint(url: str) -> str:
    """Drop URL credentials, query and fragment from saved diagnostics."""
    try:
        parts = urlsplit(url)
        return parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()
    except ValueError:
        return ""


@dataclass(frozen=True, repr=False)
class Delivery:
    """Private snapshot of a single submission, including the original rephrase authority."""

    mode: str
    batch: Optional[int]
    language: str
    selection: str
    sent_prompt: str
    prompt: Optional[str]
    automatic: Optional[str]
    instruction: bool
    routing: Dict[str, Any]
    rules: Replacements


@dataclass(frozen=True, repr=False)
class HistoryEntry:
    """A delivered transcription; kept in memory only."""

    text: str
    #: The transcript before a prompt rewrote it; empty when the text is the transcript.
    original: str
    time: datetime


@dataclass
class Batch:
    """One file selection, consumed sequentially by the GUI thread."""

    id: int
    paths: list[str]
    language: str
    index: int = 0
    results: list[str] = field(default_factory=list)


class TranscriptionPipeline:
    """Transcribe audio, route the transcript through rephrasing and deliver the final text."""

    def __init__(
        self,
        ctx: AppContext,
        output: TextOutput,
        warmup: WarmupScheduler,
        workers: WorkerThreads,
        local_engine: Optional[LocalEngineController] = None,
        switch_provider: Optional[Callable[[str], bool]] = None,
    ) -> None:
        """Requests share the warm HTTP pool (``warmup``) and the thread registry (``workers``).

        ``local_engine`` serves the "Local" provider; without it that provider reports an error.
        ``switch_provider`` changes and saves the transcription provider (False when it did not happen);
        a failed transcription offers it.
        """
        self._ctx = ctx
        self._local_engine = local_engine
        self._switch_provider = switch_provider
        self._config = ctx.config
        self._notifier = ctx.notifier
        self._output = output
        self._warmup = warmup
        self.workers = workers
        self.closing = False
        #: Final text of the latest delivered transcription (tray copy action, double-click).
        self.last_transcription = ""
        #: The latest delivered transcriptions, newest first.
        self.history: deque[HistoryEntry] = deque(maxlen=_HISTORY_SIZE)
        #: Sent form fields and raw result of the latest request per retained recording, for
        #: "mark last recording as bad"; entries go with their pruned files.
        self._recording_requests: Dict[str, Dict[str, Any]] = {}
        self.replacement_rules = Replacements("")
        self.reload_replacements()
        self._batches: deque[Batch] = deque()
        self._batch_id = 0

    def shutdown(self) -> None:
        """Invalidate queued deliveries while workers unwind."""
        self.closing = True
        self._batches.clear()

    def reload_replacements(self) -> None:
        """Compile the saved correction rules; invalid rules disable corrections until fixed."""
        try:
            self.replacement_rules = Replacements(self._config["replacements_rules"])
        except ReplacementError as error:
            self.replacement_rules = Replacements("")
            logging.warning("replacements_config_invalid line=%s; corrections disabled until settings are fixed", error.line)

    # --- Transcription -------------------------------------------------------------------
    def start(
        self,
        audio_path: str,
        output_mode: str = "insert",
        transformation_prompt: Optional[str] = None,
        timing: Optional[OperationTiming] = None,
        use_auto_prompt: bool = True,
        instruction_selected: bool = False,
        batch: Optional[int] = None,
        language: Optional[str] = None,
        selection_context: str = "",
        retry: Optional[Delivery] = None,
        snapshot: Optional[Dict[str, Any]] = None,
        rules: Optional[Replacements] = None,
    ) -> None:
        """Transcribe ``audio_path`` on a worker thread.

        Args:
            audio_path: Local path of the audio/video file to transcribe.
            output_mode: 'insert' types the result into the focused field; 'clipboard' copies
                it to the clipboard instead (better when no text field is focused yet).
            transformation_prompt: Optional system prompt selected for this microphone recording.
            timing: Recording-stop timing, or a fresh operation for a file transcription.
            use_auto_prompt: False when "None" was picked in the palette for this recording.
            instruction_selected: The palette choice was the instruction entry (run as an order).
            batch: The batch this file belongs to (see ``start_batch``); None for single requests.
            language: Spoken language for this request ("" detects it); None uses the settings.
        """
        config = snapshot or self._config
        timing = timing or OperationTiming()
        if self.closing:
            timing.finish("cancelled")
            return
        if snapshot is not None and (
            configured_target(config) != configured_target(self._config)
            or not same_transcription_keys(config, self._config)
            or any(config.get(key) != self._config.get(key) for key in ("proxy_url", "use_local_px_proxy"))
            or not transcription_configured(self._config)
        ):
            self._notifier.show(self._ctx.tr("transcription_settings_changed_message"), BALLOON_WARNING_MS)
            timing.finish("settings_changed")
            return
        if not transcription_configured(self._config):
            timing.finish("not_configured")
            self._notifier.show(self._ctx.tr("recording_no_api_keys"), BALLOON_WARNING_MS)
            if self._in_batch(batch):
                current = self._batches[0]
                self._batches.clear()
                if current.results:
                    text = "\n\n".join(current.results)
                    self._remember(text)

                    def copy_partial() -> None:
                        self.copy_result(text)

                    self._output.enqueue_copy(copy_partial)
            return
        timing.mark("transcription_queued")
        self._warmup.touch()
        # Retained microphone WAVs (including retries) use the selected recording format; the worker
        # resolves ffmpeg only if a long recording still exceeds the upload limit.
        recording_format = config.get("recording_format", "wav") if self._ctx.recordings.owns(audio_path) else None
        request = build_request(
            config, audio_path, self._target(), self._ctx.transcription_keys, timing.operation_id, recording_format, language
        )
        extracts_video = bool(request.ffmpeg_path) and is_video_file(audio_path)
        converts_audio = bool(request.ffmpeg_path) and needs_audio_normalization(audio_path)
        # Snapshot the language together with the worker settings. A later settings change must
        # not make the status balloon disagree with the language used by this in-flight request.
        lang_code = request.language

        # Persistent spinner balloon: it stays until the result/error handler ends it, so the hint
        # tracks the real worker state instead of a fixed timeout. For videos it opens on the
        # "extracting…"/"converting…" phase; the worker emits `transcribing` once ffmpeg is done.
        prefix = self._batch_progress_prefix(batch)
        if extracts_video or converts_audio:
            key = "extracting_video_audio_message" if extracts_video else "converting_audio_message"
            self._notifier.show(prefix + self._ctx.tr(key, filename=os.path.basename(audio_path)), 0, spinner=True)
        else:
            self._notifier.show(prefix + self._transcription_progress_message(lang_code), 0, spinner=True)

        worker = TranscriptionWorker(request, timing=timing, tr=self._ctx.tr)
        if recording_format is not None:
            store = self._ctx.recordings
            store.retain(audio_path)
            entry = self._remember_request(request, transformation_prompt, timing.operation_id, config)

            def diagnostics(details: Dict[str, Any]) -> None:
                if not completed and self._recording_requests.get(audio_path) is entry:
                    entry["diagnostics"] = details

            worker.diagnostics.connect(diagnostics)

            def release() -> None:
                if UploadThread.active(audio_path):
                    QTimer.singleShot(100, release)
                    return
                store.release(audio_path)

        completed = False

        def progress(message: str) -> None:
            if not self.closing and not completed and (batch is None or self._in_batch(batch)):
                self._notifier.show(prefix + message, 0, spinner=True)

        tr = self._ctx.tr
        worker.compressing.connect(lambda name: progress(tr("compressing_audio_message", filename=name)))
        worker.engine_loading.connect(lambda: progress(tr("local_engine_loading_message")))
        worker.transcribing.connect(lambda: progress(self._transcription_progress_message(lang_code)))
        worker.splitting.connect(lambda name, parts: progress(tr("splitting_audio_message", filename=name, parts=parts)))
        worker.transcribing_part.connect(
            lambda part, parts: progress(
                tr("transcription_part_progress_message", part=part, parts=parts, language=self._language_name(lang_code))
            )
        )
        delivery = (
            replace(retry, sent_prompt=request.prompt)
            if retry
            else Delivery(
                mode=output_mode,
                batch=batch,
                language=lang_code,
                selection=selection_context,
                sent_prompt=request.prompt,
                prompt=transformation_prompt,
                automatic=auto_apply_prompt(config.get("post_rephrasing_entries", []))
                if use_auto_prompt and rephrasing_configured(config)
                else None,
                instruction=instruction_selected,
                routing=deepcopy(config),
                rules=rules or self.replacement_rules,
            )
        )

        def claim() -> bool:
            nonlocal completed
            if completed:
                return False
            completed = True
            if recording_format is not None:
                release()
            if self.closing or (batch is not None and not self._in_batch(batch)):
                timing.finish("cancelled")
                return False
            return True

        def finished(text: str) -> None:
            if claim():
                if recording_format is not None and self._recording_requests.get(audio_path) is entry:
                    entry["transcription"] = text
                self.on_transcription_finished(text, delivery, timing)

        def failed(message: str, path: str) -> None:
            if claim():
                if recording_format is not None and self._recording_requests.get(audio_path) is entry:
                    entry["error"] = "transcription_failed"
                self.on_transcription_error(message, path, delivery, timing)

        worker.finished.connect(finished)
        worker.error.connect(failed)
        self.workers.start(worker, (worker.finished, worker.error), queued=lambda: timing.mark("transcription_worker_queued"))

    def _target(self) -> TranscriptionTarget:
        """The configured provider, or the local engine's real address (started if needed)."""
        target = configured_target(self._config)
        if provider_for_url(target.endpoint) != LOCAL_PROVIDER:
            return target
        # The engine runs the model of its own settings page, at its own address.
        engine = self._local_engine
        problem = engine.problem() if engine is not None else "local_engine_disabled"
        if problem:
            reason = self._ctx.tr("local_engine_unusable_error", reason=self._ctx.tr(problem))
            return TranscriptionTarget(target.endpoint, LOCAL_TRANSCRIPTION_MODEL, local_error=reason)
        assert engine is not None
        engine.ensure_running()
        return TranscriptionTarget(engine.endpoint(), LOCAL_TRANSCRIPTION_MODEL, local_wait_s=READY_WAIT_S)

    def _remember_request(
        self, request: TranscriptionRequest, transformation_prompt: Optional[str], attempt: str, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Store what is sent for a recording (no API key); a retry of the same file replaces its entry."""
        fields = transcription_form_fields(
            request.model, request.prompt, request.temperature, request.language.lower() if request.language else "", request.wants_details
        )
        # Retained recordings are pruned by age; drop the entries of files that are gone.
        self._recording_requests = {path: entry for path, entry in self._recording_requests.items() if os.path.exists(path)}
        self._recording_requests[request.audio_path] = {
            "attempt_id": attempt,
            "requested_at": datetime.now().isoformat(timespec="seconds"),
            "api_endpoint": _export_endpoint(request.api_endpoint),
            "form_fields": fields,
            "recording_format": request.recording_format,
            "recording_bitrate_kbps": request.recording_bitrate_kbps if request.recording_format == "aac" else None,
            "gain_db": config.get("gain_db"),
            "gain_normalize": bool(config.get("gain_normalize", False)),
            "rephrasing_prompt": transformation_prompt,
            "transcription": None,
            "error": None,
            "diagnostics": None,
        }

        return self._recording_requests[request.audio_path]

    def recording_request(self, audio_path: str) -> Optional[Dict[str, Any]]:
        """The latest request sent for a retained recording, if it ran in this session."""
        entry = self._recording_requests.get(audio_path)
        return dict(entry) if entry is not None else None

    @staticmethod
    def _language_name(lang_code: str) -> str:
        """The display name of a language code for the spinner texts."""
        return next((name for name, code in LANGUAGES.items() if code == lang_code), lang_code or "Detect Language")

    def _transcription_progress_message(self, lang_code: str) -> str:
        """Return the localized spinner text with the request's language display name."""
        return self._ctx.tr("transcription_progress_message", language=self._language_name(lang_code))

    def on_transcription_finished(self, text: str, delivery: Delivery, timing: OperationTiming) -> None:
        """Route only to the authorized destination selected at submission."""
        batch = delivery.batch
        timing.mark("transcription_result_received")
        processed = usable_transcript(text, delivery.sent_prompt)
        if processed is None:
            timing.finish("no_speech")
            if self._in_batch(batch):
                logging.info("Batch file produced no usable speech; skipping it.")
                self._advance_batch(None)
                return
            self._notifier.show(self._ctx.tr("no_speech_recognized_message"), BALLOON_SHORT_MS)
            logging.info("Transcription result was empty or matched the prompt, ignoring.")
            return

        processed = self._apply_replacements(processed, timing, delivery)
        timing.mark("result_processed")
        saved = delivery.routing
        plan = plan_rephrase(processed, saved, delivery.prompt, delivery.selection, delivery.automatic, delivery.instruction)
        if plan is None or not self.rephrase_authorized(saved, with_selection=bool(plan.context)):
            self.finalize_output(processed, output_mode=delivery.mode, timing=timing, batch=batch)
        else:
            self._start_post_transcription_rephrase(plan, processed, delivery.mode, timing, batch, saved)

    def rephrase_authorized(self, saved: Dict[str, Any], *, with_selection: bool = False) -> bool:
        """Withdraw a pending rephrase if the endpoint or permission changed."""
        live = self._config
        if self.closing or (with_selection and not instruction_entry(live.get("post_rephrasing_entries", []))["use_selection_context"]):
            return False
        return (
            rephrasing_configured(saved)
            and rephrasing_configured(live)
            and all(
                saved.get(key) == live.get(key)
                for key in ("rephrasing_api_url", "rephrasing_key_profile_id", "proxy_url", "use_local_px_proxy")
            )
            and selected_api_key(saved, "rephrasing") == selected_api_key(live, "rephrasing")
        )

    def _apply_replacements(self, text: str, timing: OperationTiming, delivery: Delivery) -> str:
        """Apply the rules selected at submission."""
        rules = delivery.rules
        enabled = delivery.routing["replacements_enabled"]
        matches = 0
        matched_lines: list[int] = []
        with timing.span("replacements"):
            if enabled:
                text, matches, matched_lines = rules.apply(text)
        logging.info(
            "replacements_check op=%s enabled=%s rules=%s terms=%s text_chars=%s matches=%s matched_rules=%s",
            timing.operation_id,
            enabled,
            rules.rule_count,
            rules.term_count,
            len(text),
            matches,
            matched_lines,
        )
        return text

    def on_transcription_error(self, error_message: str, audio_file_path: str, delivery: Delivery, timing: OperationTiming) -> None:
        """Offer retry with this take's context and language."""
        batch = delivery.batch
        logging.error("transcription_failed op=%s", timing.operation_id)
        timing.finish("transcription_failed")
        # In a batch, don't block on a modal retry dialog — log, skip this file, and keep going.
        if self._in_batch(batch):
            logging.warning("Batch file failed, skipping: %s", audio_file_path)
            self._advance_batch(None)
            return
        self._notifier.show(self._ctx.tr("transcription_failed_message"), BALLOON_WARNING_MS)

        tr = self._ctx.tr
        retry = tr("retry_button")
        others = {provider_label(tr, provider): provider for provider in self._other_providers()}
        clicked = message_dialog.show_dialog(
            None,
            tr("transcription_error_title"),
            tr("transcription_error_text", error_message=error_message, audio_file_path=audio_file_path),
            [(tr("dialog_close_button"), message_dialog.SECONDARY), (retry, message_dialog.PRIMARY)],
            message_dialog.ERROR,
            choices=(tr("switch_provider_button"), list(others)) if others else None,
        )
        if clicked in others:
            if self._switch_provider is None or not self._switch_provider(others[clicked]):
                return
        elif clicked != retry:
            return
        self.start(
            audio_file_path,
            output_mode=delivery.mode,
            transformation_prompt=delivery.prompt,
            timing=OperationTiming("retry"),
            language=delivery.language,
            retry=delivery,
        )

    def _other_providers(self) -> List[str]:
        """The providers a failed transcription can be sent to instead, without any further setup."""
        if self._switch_provider is None:
            return []
        current = provider_for_url(self._config.get("api_endpoint", ""))
        ready = [provider for provider in PROVIDER_NAMES if transcription_provider_ready(self._config, provider)]
        if self._local_engine is not None and not self._local_engine.problem():
            ready.append(LOCAL_PROVIDER)
        return [provider for provider in ready if provider != current]

    # --- Rephrasing ----------------------------------------------------------------------
    def start_rephrasing(
        self,
        system_prompt: str,
        user_prompt: str,
        context: str,
        timing: Optional[OperationTiming],
        on_finished: Callable[[str, OperationTiming], None],
        on_empty: Callable[[OperationTiming], None],
        on_error: Callable[[str, OperationTiming], None],
        routing: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Snapshot the rephrasing API settings into a worker and run it; handlers get the timing."""
        timing = timing or OperationTiming("rephrase")
        if self.closing:
            timing.finish("cancelled")
            return
        timing.mark("rephrase_queued")
        self._warmup.touch()
        settings = routing or self._config
        worker = RephrasingWorker(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            api_url=settings["rephrasing_api_url"],
            api_key=selected_api_key(settings, "rephrasing"),
            model=settings["rephrasing_model"],
            temperature=settings["rephrasing_temperature"],
            context=context,
            proxies=proxies_for(settings),
            timing=timing,
        )
        operation = worker.timing
        completed = False

        def complete(callback: Callable[..., None], *args: Any) -> None:
            nonlocal completed
            if completed:
                return
            completed = True
            if self.closing:
                operation.finish("cancelled")
            else:
                callback(*args, operation)

        worker.finished.connect(lambda text: complete(on_finished, text))
        worker.empty.connect(lambda: complete(on_empty))
        worker.error.connect(lambda message: complete(on_error, message))
        self.workers.start(worker, (worker.finished, worker.empty, worker.error), queued=lambda: operation.mark("rephrase_worker_queued"))

    def _start_post_transcription_rephrase(
        self,
        plan: RephrasePlan,
        original_text: str,
        output_mode: str,
        timing: OperationTiming,
        batch: Optional[int],
        routing: Dict[str, Any],
    ) -> None:
        """Run the planned rephrasing/LivePrompt request; the spinner stays up until it ends."""
        # Preview the FINAL prompt actually sent (after trigger stripping), shortened to keep the
        # balloon compact. The spinner ignores its timeout.
        self._notifier.show(
            self._batch_progress_prefix(batch) + self._ctx.tr("rephrasing_transcript_message", processed_text=shorten(plan.user_prompt)),
            0,
            spinner=True,
        )

        def deliver_original(spinner_active: bool, operation: OperationTiming) -> None:
            """Fall back to the unmodified transcription."""
            self.finalize_output(
                original_text,
                spinner_active=spinner_active,
                output_mode=output_mode,
                timing=operation,
                outcome="rephrase_failed_fallback",
                batch=batch,
            )

        def on_error(error_message: str, operation: OperationTiming) -> None:
            """Replace the spinner with the error notice, then deliver the raw text without hiding it."""
            logging.error("rephrase_failed op=%s", operation.operation_id)
            self._notifier.show(self._ctx.tr("rephrasing_failed_message", error=error_message), BALLOON_ERROR_MS)
            deliver_original(False, operation)

        self.start_rephrasing(
            plan.system_prompt,
            plan.user_prompt,
            plan.context,
            timing,
            on_finished=lambda text, operation: self.finalize_output(
                text, spinner_active=True, output_mode=output_mode, timing=operation, batch=batch, original=original_text
            ),
            # An empty answer is no hard failure: deliver the raw text and let finalize end the spinner.
            on_empty=lambda operation: deliver_original(True, operation),
            on_error=on_error,
            routing=routing,
        )

    # --- Delivery ------------------------------------------------------------------------
    def finalize_output(
        self,
        text: str,
        spinner_active: bool = True,
        output_mode: str = "insert",
        timing: OperationTiming = NO_TIMING,
        outcome: str = "ok",
        batch: Optional[int] = None,
        original: str = "",
    ) -> None:
        """Deliver the final text (insert or clipboard) and end the spinner balloon.

        Args:
            text: The text to insert/copy.
            spinner_active: Whether the persistent spinner is still showing and must be hidden.
                False when a caller already replaced it with a normal balloon (e.g. an error).
            output_mode: 'insert' types the text into the focused field; 'clipboard' copies it.
            timing: The operation whose text is being delivered.
            outcome: Distinguishes normal completion from a rephrasing fallback.
            batch: The batch the text belongs to, if any; its files are collected, not delivered.
            original: The transcript a prompt turned into ``text``, if one did.
        """
        if batch is not None and not self._in_batch(batch):
            return
        # In a batch, capture this file's text and trigger the next one instead of delivering now;
        # the joined result is copied once the whole batch finishes.
        if self._in_batch(batch):
            timing.finish("batch_buffered")
            self._advance_batch(text)
            return
        self._remember(text, original)
        timing.mark("output_start")

        def delivered(success: bool) -> None:
            if success and spinner_active:
                if output_mode == "clipboard":
                    self._show_done("transcribed_to_clipboard_message", BALLOON_INFO_MS, timing)
                else:
                    self._show_done("transcription_done_message", BALLOON_CONFIRM_MS, timing)
            timing.mark("output_end")
            timing.finish(outcome if success else "output_failed")

        if output_mode == "clipboard":
            self._output.enqueue_copy(lambda: delivered(self.copy_result(text, timing)), timing)
        else:
            self._output.insert(text, timing=timing, done=delivered)

    def copy_result(self, text: str, timing: OperationTiming = NO_TIMING) -> bool:
        """Keep the text available for an explicit retry when another app owns the clipboard."""
        self.last_transcription = text
        return self._write_clipboard(text, timing)

    def _remember(self, text: str, original: str = "") -> None:
        """Offer ``text`` again in the tray menu."""
        self.last_transcription = text
        self.history.appendleft(HistoryEntry(text, original if original != text else "", datetime.now()))

    def _write_clipboard(self, text: str, timing: OperationTiming = NO_TIMING) -> bool:
        """Copy ``text``; a clipboard held by another app is reported in a balloon."""
        try:
            with timing.span("clipboard_write"):
                copykitten.copy(text)
        except Exception as error:
            logging.warning("copy_failed op=%s error=%s", timing.operation_id, type(error).__name__)
            self._notifier.show(self._ctx.tr("clipboard_busy_message"), BALLOON_WARNING_MS)
            return False
        return True

    def _show_done(self, message_key: str, duration_ms: int, timing: OperationTiming) -> None:
        """Checkmark balloon; confidence and second-request notes follow in brackets, shown 44% longer.

        Without expert mode there are no figures, only a request to check a doubtful result.

        The notes are green, yellow when the second transcription was used or the confidence is
        getting low (below 70% of the quality fallback threshold), red below the threshold itself.
        """
        tr, notes = self._ctx.tr, timing.notes
        parts = []
        threshold = float(self._config.get("transcription_second_pass_logprob", -0.5))
        average = notes.get("avg_logprob")
        doubtful = average is not None and average < threshold
        if not expert_mode_shown(self._config):
            if doubtful:
                parts.append(tr("result_note_doubtful"))
            notes = {}
        if "avg_logprob" in notes:
            parts.append(tr("result_note_logprob", value=f"{notes['avg_logprob']:.2f}"))
        if "second_pass" in notes:
            parts.append(tr(f"result_note_second_pass_{notes['second_pass']}"))
        if "hedge_winner" in notes:
            parts.append(tr("result_note_hedge_won" if notes["hedge_winner"] == 2 else "result_note_hedge_started"))
        if not parts:
            self._notifier.show(tr(message_key), duration_ms, check=True)
            return
        level = "good"
        if notes.get("second_pass") == "second" or (average is not None and average < threshold * _WARN_SHARE):
            level = "warn"
        if doubtful:
            level = "bad"
        self._notifier.show(tr(message_key), int(duration_ms * 1.44), check=True, detail=" · ".join(parts), detail_level=level)

    def copy_last_transcription(self) -> None:
        """Copy the last delivered text to the clipboard again."""
        if self.closing:
            return
        if not self.last_transcription:
            self._notifier.show(self._ctx.tr("no_transcription_to_copy_message"), BALLOON_SHORT_MS)
            return
        self._copy_again(self.last_transcription, "transcription_copied_message")

    def copy_from_history(self, text: str) -> None:
        """Copy an earlier text (or an original transcript); the last transcription stays the last one."""
        if not self.closing:
            self._copy_again(text, "text_copied_message")

    def _copy_again(self, text: str, message_key: str) -> None:
        def copy() -> None:
            if self._write_clipboard(text):
                self._notifier.show(self._ctx.tr(message_key), BALLOON_SHORT_MS)

        self._output.enqueue_copy(copy)

    # --- Batch file transcription (several picked files -> one joined clipboard result) ---
    def start_batch(self, paths: List[str], language: Optional[str] = None) -> None:
        """Transcribe several files sequentially in ``language`` and join the results with blank lines.

        Each file runs through the normal transcription (+ optional rephrasing) pipeline; the
        per-file result is captured in ``finalize_output`` instead of being copied, and the
        combined text lands on the clipboard once the last file is done. Empty or failing files
        are skipped so a single bad file never stalls the batch.
        """
        if self.closing or not paths:
            return
        self._batch_id += 1
        self._batches.append(Batch(self._batch_id, list(paths), self._config["input_language"] if language is None else language))
        if len(self._batches) == 1:
            self._transcribe_next_in_batch()

    def _in_batch(self, batch: Optional[int]) -> bool:
        return bool(self._batches and self._batches[0].id == batch)

    def _transcribe_next_in_batch(self) -> None:
        current = self._batches[0]
        self.start(current.paths[current.index], output_mode="clipboard", batch=current.id, language=current.language)

    def _advance_batch(self, text: Optional[str]) -> None:
        """Buffer one outcome and start exactly one successor."""
        current = self._batches[0]
        if text and text.strip():
            current.results.append(text.strip())
        current.index += 1
        if current.index == len(current.paths):
            self._output.enqueue_copy(lambda: self._finish_batch(current))
            return
        if self._batches:
            self._transcribe_next_in_batch()

    def _finish_batch(self, current: Batch) -> None:
        if not self._in_batch(current.id):
            return
        self._batches.popleft()
        if not current.results:
            self._notifier.show(self._ctx.tr("no_speech_recognized_message"), BALLOON_INFO_MS)
        else:
            text = "\n\n".join(current.results)
            self._remember(text)
            if self._write_clipboard(text):
                self._notifier.show(
                    self._ctx.tr("batch_transcribe_done_message", done=len(current.results), total=len(current.paths)),
                    BALLOON_NOTICE_MS,
                    check=True,
                )

        if self._batches:
            self._transcribe_next_in_batch()

    def _batch_progress_prefix(self, batch: Optional[int]) -> str:
        if not self._in_batch(batch):
            return ""
        current = self._batches[0]
        return self._ctx.tr("batch_progress_prefix", current=current.index + 1, total=len(current.paths))
