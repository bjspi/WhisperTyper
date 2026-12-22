"""Recording → transcription → output through the real controllers, with a fake microphone and API."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6.QtWidgets")
pytest.importorskip("pyaudio")

from PyQt6.QtWidgets import QApplication  # noqa: E402

import app.controllers.recording as recording_module  # noqa: E402
import app.controllers.text_output as text_output_module  # noqa: E402
from app.audio.capture import HotMicCapture, OnDemandCapture  # noqa: E402
from app.controllers.permissions import MacPermissions  # noqa: E402
from app.controllers.recording import RecordingController  # noqa: E402
from app.controllers.text_output import TextOutput  # noqa: E402
from app.controllers.transcription import TranscriptionPipeline  # noqa: E402
from app.controllers.warmup import WarmupScheduler  # noqa: E402
from app.controllers.workers import WorkerThreads  # noqa: E402
from app.core.timing import OperationTiming  # noqa: E402

TONE = b"\x00\x10\x00\xf0" * 512  # 1,024 non-silent 16-bit samples
pytestmark = pytest.mark.usefixtures("qapp")


class FakeApi(BaseHTTPRequestHandler):
    """Transcribes every upload as a phrase with a typo; chat completions answer REPHRASED."""

    uploads: list[int] = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path.endswith("/audio/transcriptions"):
            FakeApi.uploads.append(len(body))
            payload = {"text": "hello wrold"}
        else:
            payload = {"choices": [{"message": {"content": "REPHRASED"}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


class FakeStream:
    """Delivers a tone in real-time-sized blocks; nothing extra is buffered at stop."""

    def read(self, frames, **_kwargs):
        time.sleep(0.004)
        return (TONE * (frames // 1024 + 1))[: frames * 2]

    def get_read_available(self):
        return 0


class FakeMicrophone:
    """The MicrophoneInput surface HotMicCapture uses, without PyAudio."""

    target_samplerate = samplerate = 16000
    chunk_size = 1024

    def open(self, _timing=None):
        return FakeStream()

    def close(self):
        pass


@pytest.fixture
def recording(app_context):
    """Real capture controller, isolated from the network and the user's clipboard."""
    app_context.config.update(
        api_key_profiles=[key_profile("openai")],
        recording_prompt_overlay_system_position=False,
        ui_language="en",
    )
    app_context.translator.set_language("en")
    return RecordingController(
        app_context,
        permissions=Mock(),
        warmup=Mock(),
        output=Mock(),
        pipeline=Mock(),
        sounds=Mock(),
        open_settings=Mock(),
        palette_anchor=lambda: None,
    )


def wait_until(condition):
    """Process queued signals until the expected controller state or a bounded timeout."""
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert condition()


class Paster(TextOutput):
    """Records simulated paste keys instead of pressing them."""

    keys: list[str]

    def _simulate_key_combination(self, char: str) -> bool:
        assert threading.current_thread() is threading.main_thread()  # Output runs on the GUI thread.
        self.keys.append(char)
        return True


@pytest.fixture
def api():
    FakeApi.uploads.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("rephrase", [False, True])
def test_hotkey_stop_reaches_output_with_ordered_milestones(api, app_context, monkeypatch, rephrase):
    ctx = app_context
    config = ctx.config
    config.update(
        api_endpoint=f"{api}/v1/audio/transcriptions",
        rephrasing_api_url=f"{api}/v1/chat/completions",
        api_key_profiles=[{"id": "p", "name": "Local", "provider": "custom", "key": "test-key"}],
        transcription_key_profile_id="p",
        rephrasing_key_profile_id="p",
        rephrasing_model="test-model",
        min_recording_seconds=0,
        restore_clipboard=False,
        use_local_px_proxy=False,
        proxy_url="",
        # The instruction entry (added when missing) does not fire: the dictation has no trigger word.
        replacements_enabled=True,
        replacements_rules="wrold ; world",
        # The automatic prompt drives the rephrase branch (preselected in the recording palette).
        post_rephrasing_entries=[{"caption": "Fix", "text": "Fix it", "auto_apply": True}] if rephrase else [],
        windows_keep_mic_hot=True,
        input_language="en",
        # Mark the macOS permission hints as shown; their modal dialogs would block the test.
        macos_microphone_info_shown=True,
        macos_accessibility_info_shown=True,
    )
    monkeypatch.setattr(recording_module, "is_WINDOWS", True)  # Exercise the warm-microphone path everywhere.
    pasted: list[str] = []
    monkeypatch.setattr(text_output_module.copykitten, "copy", pasted.append)
    operations: list[OperationTiming] = []

    class RecordedTiming(OperationTiming):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            operations.append(self)

    monkeypatch.setattr(recording_module, "OperationTiming", RecordedTiming)

    workers = WorkerThreads()
    warmup = WarmupScheduler(config, is_recording=lambda: False, rephrasing_first=lambda: False)
    warmup.http.schedule = Mock()
    permissions = MacPermissions(ctx, dialog_parent=lambda: None)
    output = Paster(config, ctx.tr, ctx.notifier.show, permissions.warn)
    output.keys = []
    pipeline = TranscriptionPipeline(ctx, output, warmup, workers)
    recording = RecordingController(
        ctx,
        permissions=permissions,
        warmup=warmup,
        output=output,
        pipeline=pipeline,
        sounds=Mock(),
        open_settings=Mock(),
        palette_anchor=lambda: None,
    )
    recording.hot_mic = HotMicCapture(FakeMicrophone(), idle_expired=lambda: False, on_block=recording._update_latest_audio_level)
    states: list[bool] = []
    recording.state_changed.connect(states.append)

    try:
        recording.toggle()
        assert recording.is_recording and states == [True]
        warmup.http.schedule.assert_called()  # Prewarm on recording start.
        wait_until(lambda: bool(recording.hot_mic._frames))
        recording.switch_input_language("de")
        assert recording.is_recording and states == [True]
        ctx.save_config_keys.assert_called_once_with("input_language", "prompt", "transcription_prompts")
        detected_ns = time.perf_counter_ns()
        recording.toggle(detected_ns=detected_ns)
        wait_until(lambda: "operation_end" in operations[-1]._events and not workers.running)
    finally:
        recording.hot_mic.stop()
        wait_until(lambda: not workers.running)
        warmup.close()

    expected_text = "REPHRASED" if rephrase else "hello world"
    assert output.keys == ["v"] and pasted == [expected_text]
    assert pipeline.last_transcription == expected_text
    request = pipeline.recording_request(ctx.recordings.latest())
    assert request["form_fields"]["language"] == "de"
    assert states == [True, False] and FakeApi.uploads
    start, stop = operations
    assert start.source == "recording_start" and stop.source == "recording"
    assert "capture_request_start" in start._events
    events = stop._events
    assert events["stop"] == detected_ns
    # Guard the handoffs. The timing and transport suites cover individual phases.
    milestones = ["stop", "recording_stopped", "file_write_end", "transcription_http_request_sent", "transcription_result_received"]
    if rephrase:
        milestones.append("rephrase_worker_ready")
    milestones.extend(["text_commit_end", "output_end", "operation_end"])
    times = [events[name] for name in milestones]
    assert times == sorted(times)
    assert "recording_tail_timeout" not in events


OPENAI_URLS = ("https://api.openai.com/v1/audio/transcriptions", "https://api.openai.com/v1/chat/completions")
CUSTOM_CHAT_URL = "https://llm.example/v1/chat/completions"


def key_profile(provider):
    return {"id": "p", "name": "Key", "provider": provider, "key": "sk-test"}


def offered_and_warmed(recording):
    """The prompt captions the recording palette offers for ``config`` and the endpoints it warms (or None)."""
    config = recording._config
    recording.show_prompt_palette = Mock()
    recording._show_feedback()
    offered = [prompt["caption"] for prompt in recording.show_prompt_palette.call_args.args[0]]
    warmup = WarmupScheduler(config, is_recording=lambda: False, rephrasing_first=lambda: False)
    warmup.http.schedule = Mock()
    try:
        warmup.schedule(activate=True)
        warmed = warmup.http.schedule.call_args.args[0] if warmup.http.schedule.called else None
    finally:
        warmup.close()
    return offered, warmed


@pytest.mark.parametrize(
    ("overrides", "offered", "warmed"),
    [
        ({}, [], None),
        # Keys of another provider send nothing to the configured OpenAI endpoints.
        ({"api_key_profiles": [key_profile("groq")]}, [], None),
        ({"api_key_profiles": [key_profile("openai")]}, ["Fix"], OPENAI_URLS),
        ({"api_key_profiles": [key_profile("openai")], "rephrasing_enabled": False}, [], (OPENAI_URLS[0], "")),
        # Not having a key is not the measure: a custom server may need none.
        ({"rephrasing_api_url": CUSTOM_CHAT_URL, "rephrasing_key_profile_id": "none"}, ["Fix"], ("", CUSTOM_CHAT_URL)),
    ],
    ids=["no key", "other provider's key", "matching key", "rephrasing switched off", "keyless custom server"],
)
def test_palette_prompts_and_warmed_endpoints_follow_the_usable_providers(recording, overrides, offered, warmed):
    recording._config.update(
        api_key_profiles=[], post_rephrasing_entries=[{"caption": "Fix", "text": "Fix it", "show_during_recording": True}]
    )
    recording._config.update(overrides)
    assert offered_and_warmed(recording) == (offered, warmed)


def test_palette_clicks_decide_between_explicit_automatic_and_raw(recording):
    recording._config["post_rephrasing_entries"] = [{"caption": "Fix", "text": "Fix it", "auto_apply": True}]
    recording._reset_prompt_choice()
    assert recording.rephrasing_expected()  # The preselected automatic prompt applies without a click.
    recording._on_prompt_selected(None)  # "None"
    assert (recording.current_prompt, recording.use_auto_prompt) == (None, False)
    assert not recording.rephrasing_expected()
    recording._on_prompt_selected({"text": "Mail it", "kind": "prompt"})  # Beats LivePrompt and the automatic prompt.
    assert (recording.current_prompt, recording.use_auto_prompt) == ("Mail it", True)
    assert not recording.current_prompt_is_instruction
    recording._on_prompt_selected({"text": "Carry it out", "kind": "instruction"})  # The instruction runs as an order.
    assert (recording.current_prompt, recording.current_prompt_is_instruction) == ("Carry it out", True)
    assert recording._warmup.schedule.call_count == 2


def test_recording_palette_offers_language_choices_only_when_enabled(recording, app_context, monkeypatch):
    ctx = app_context
    config = ctx.config
    config.update(input_language="de", recording_palette_languages=["en", ""])
    overlay = Mock(_instance=None)
    monkeypatch.setattr(recording_module, "RecordingPromptOverlay", overlay)
    picks = []
    recording.input_language_changed.connect(picks.append)

    recording.show_prompt_palette([])
    assert overlay.call_args.kwargs["language_switch"] is None
    config["recording_palette_language_switch"] = True
    recording.show_prompt_palette([])
    switch = overlay.call_args.kwargs["language_switch"]
    assert switch.current == "de"
    assert [(option.code, option.caption, option.tooltip) for option in switch.languages] == [
        ("", "Auto", "Detect language"),
        ("en", "EN", "English"),
        ("de", "DE", "Deutsch"),
    ]

    switch.on_selected("")
    assert config["input_language"] == "" and picks == [""]
    ctx.save_config_keys.assert_called_once_with("input_language", "prompt", "transcription_prompts")
    recording.show_prompt_palette([])
    assert overlay.call_args.kwargs["language_switch"].current == ""


class GatedMicrophone(FakeMicrophone):
    """A microphone whose stream delivers nothing until ``open_gate`` is set."""

    def __init__(self):
        """Start with the gate closed."""
        self.open_gate = threading.Event()

    def open(self, _timing=None):
        gate, stream = self.open_gate, FakeStream()

        class Gated:
            def read(self, frames, **kwargs):
                gate.wait()
                return stream.read(frames, **kwargs)

            def get_read_available(self):
                return 0

        return Gated()


def test_palette_waits_for_audio_and_its_buttons_restart_and_cancel(recording, monkeypatch):
    recording._config.update(windows_keep_mic_hot=True, post_rephrasing_entries=[{"caption": "Fix", "text": "Fix it", "auto_apply": True}])
    monkeypatch.setattr(recording_module, "is_WINDOWS", True)
    monkeypatch.setattr(recording_module.RecordingPromptOverlay, "show", lambda self: None)
    microphone = GatedMicrophone()
    recording.hot_mic = HotMicCapture(
        microphone,
        idle_expired=lambda: False,
        on_block=recording._update_latest_audio_level,
        on_recording_audio=recording._report_recording_audio,
    )
    overlay = recording_module.RecordingPromptOverlay
    states: list[bool] = []
    recording.state_changed.connect(states.append)

    try:
        recording.toggle()
        QApplication.processEvents()
        assert recording.is_recording and overlay._instance is None  # The microphone delivered nothing yet.

        microphone.open_gate.set()
        wait_until(lambda: overlay._instance is not None)
        palette = overlay._instance
        assert palette.timer_label.text() == "0:00"

        recording._on_prompt_selected({"text": "Mail it", "kind": "prompt"})
        recording.push_to_talk_active = True
        palette.restart_button.click()
        assert overlay._instance is palette
        assert recording.is_recording and recording.push_to_talk_active
        assert (recording.current_prompt, recording.use_auto_prompt) == ("Mail it", True)

        palette.pause_button.click()
        assert recording.is_recording and recording.is_paused
        palette.restart_button.click()  # Starting over records again right away.
        assert not recording.is_paused and palette._paused_since is None

        palette.cancel_button.click()
        assert not recording.is_recording and overlay._instance is None
        assert recording.current_prompt is None
    finally:
        microphone.open_gate.set()
        recording.hot_mic.stop()

    assert states == [True, False]
    recording._pipeline.start.assert_not_called()
    recording._sounds.play.assert_called_once_with("sound_start.wav")  # No stop sound on discard.


class UnopenableMicrophone(FakeMicrophone):
    """A microphone without a usable device: every open fails."""

    device_name = ""

    def open(self, _timing=None):
        raise OSError("no input device")


def test_failed_stream_open_ends_the_recording_on_the_gui_thread(recording, monkeypatch):
    recording._config.update(windows_keep_mic_hot=False)
    monkeypatch.setattr(recording_module.macos_recorder, "available", lambda: False)
    recording.on_demand = OnDemandCapture(
        UnopenableMicrophone(), on_block=recording._update_latest_audio_level, on_failure=recording._on_capture_open_failed
    )
    states: list[bool] = []
    recording.state_changed.connect(states.append)

    recording.toggle()
    recording.push_to_talk_active = True
    assert recording.is_recording and states == [True]
    wait_until(lambda: not recording.is_recording)

    assert states == [True, False]  # The tray meter and the cancel action follow the failed take.
    assert not (recording.is_recording or recording.is_paused or recording.push_to_talk_active)
    assert not recording._feedback_pending
    recording._notifier.show.assert_called_with(recording._ctx.tr("no_microphone_signal_message"), recording_module.BALLOON_INFO_MS)


class UnpluggedMicrophone(FakeMicrophone):
    """Delivers a few blocks, then every read fails like after unplugging the device."""

    device_name = "USB"
    device_index = 1

    def open(self, _timing=None):
        class Unplugged(FakeStream):
            blocks = 3

            def read(self, frames, **kwargs):
                if not self.blocks:
                    raise OSError("device unplugged")
                self.blocks -= 1
                return super().read(frames, **kwargs)

        return Unplugged()


def test_a_microphone_failing_mid_take_hands_over_the_audio_recorded_so_far(recording, monkeypatch):
    recording._config.update(windows_keep_mic_hot=False)
    monkeypatch.setattr(recording_module.macos_recorder, "available", lambda: False)
    monkeypatch.setattr(recording_module.RecordingPromptOverlay, "show", lambda self: None)
    recording.on_demand = OnDemandCapture(
        UnpluggedMicrophone(),
        on_block=recording._update_latest_audio_level,
        on_failure=recording._on_capture_open_failed,
        on_recording_audio=recording._report_recording_audio,
    )
    stopped = Mock(wraps=recording.on_demand.stop_recording)
    monkeypatch.setattr(recording.on_demand, "stop_recording", stopped)

    recording.toggle()
    wait_until(lambda: not recording.is_recording)

    stopped.assert_called_once()  # Stopped and submitted, not cancelled.
    assert b"".join(recording.on_demand._frames) == TONE * 3
    recording._pipeline.workers.submit.assert_called_once()


def test_a_microphone_picked_during_a_take_is_opened_after_it(recording, monkeypatch):
    recording._config.update(windows_keep_mic_hot=True)
    monkeypatch.setattr(recording_module, "is_WINDOWS", True)
    recording.hot_mic = Mock(running=True, stop=Mock(return_value=True))
    recording.hot_mic.stop_recording.return_value = lambda: [TONE]

    recording.toggle()
    recording.apply_input_device_selection()
    recording.hot_mic.stop.assert_not_called()  # The running take keeps its stream.

    recording.toggle()
    recording.hot_mic.stop.assert_called_once()  # The next open uses the new device.


def test_blocked_preflight_keeps_qt_responsive_and_cancellation_suppresses_dialog(qapp, app_context, monkeypatch):
    from types import SimpleNamespace

    from PyQt6.QtCore import QTimer

    from app.controllers import tray

    entered = threading.Event()
    release = threading.Event()
    tick = threading.Event()

    def probe(*args, **kwargs):
        entered.set()
        release.wait(5)
        return 2

    dialog = Mock()
    monkeypatch.setattr(tray, "upload_parts", probe)
    monkeypatch.setattr(tray, "ask_language", dialog)
    pipeline = TranscriptionPipeline(app_context, Mock(), Mock(), WorkerThreads())
    controller = SimpleNamespace(_picker_generation=0, _pipeline=pipeline, _ctx=app_context, _window=None)
    try:
        tray.TrayController._preflight(controller, ["video.mp4"], "ffmpeg")
        wait_until(entered.is_set)
        QTimer.singleShot(0, tick.set)
        wait_until(tick.is_set)
        assert pipeline.workers.running
        tray.TrayController.cancel_preflight(controller)
    finally:
        release.set()
        wait_until(lambda: not pipeline.workers.running)
    dialog.assert_not_called()
