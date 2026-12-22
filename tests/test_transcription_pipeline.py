"""Result routing of the transcription pipeline: batch files are collected, everything else is delivered."""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt6.QtWidgets")
import app.controllers.transcription as pipeline_module  # noqa: E402
import app.services.transcription_requests as transcription_requests  # noqa: E402
from app.controllers.transcription import TranscriptionPipeline  # noqa: E402


@pytest.fixture
def pipeline(app_context, monkeypatch):
    """Use real worker signals without launching a thread or touching the clipboard."""
    app_context.config.update(replacements_enabled=False, post_rephrasing_entries=[])
    app_context.config.update(api_endpoint="https://test.invalid/api", transcription_key_profile_id="none")
    monkeypatch.setattr(transcription_requests, "resolve_ffmpeg", lambda _setting: None)
    output = Mock()
    output.enqueue_copy.side_effect = lambda action, *_: action()
    return TranscriptionPipeline(app_context, output, Mock(), Mock())


def test_dictation_is_inserted_while_batch_skips_failed_and_empty_files(pipeline, monkeypatch):
    copied = []
    monkeypatch.setattr(pipeline_module.copykitten, "copy", copied.append)
    dialog = Mock()
    monkeypatch.setattr(pipeline_module.message_dialog, "show_dialog", dialog)
    pipeline.start_batch(["one.wav", "empty.wav", "failed.wav", "last.wav"])
    pipeline.start("dictation.wav")
    workers = pipeline.workers.start
    first, dictation = [call.args[0] for call in workers.call_args_list]

    dictation.finished.emit("Dictated text.")
    assert pipeline._output.insert.call_args.args[0] == "Dictated text."
    assert workers.call_count == 2 and copied == []

    pipeline.start("silent.wav")
    workers.call_args.args[0].finished.emit("")
    pipeline._output.insert.assert_called_once()
    first.finished.emit("First file.")
    workers.call_args.args[0].finished.emit("")
    workers.call_args.args[0].error.emit("boom", "failed.wav")
    assert [call.args[0].audio_path for call in workers.call_args_list] == [
        "one.wav",
        "dictation.wav",
        "silent.wav",
        "empty.wav",
        "failed.wav",
        "last.wav",
    ]
    assert copied == []
    workers.call_args.args[0].finished.emit("Last file.")
    assert copied == ["First file.\n\nLast file."]
    assert pipeline.last_transcription == copied[0]
    dialog.assert_not_called()


@pytest.mark.parametrize("language", ["de", ""])
def test_retry_uses_the_requests_language_after_the_setting_changes(pipeline, monkeypatch, language):
    monkeypatch.setattr(pipeline_module.message_dialog, "show_dialog", lambda *_args, **_kw: pipeline._ctx.tr("retry_button"))

    pipeline._config["input_language"] = language
    pipeline.start("dictation.wav")
    original = pipeline.workers.start.call_args.args[0]
    pipeline._config["input_language"] = "fr"
    original.error.emit("boom", "dictation.wav")
    retry = pipeline.workers.start.call_args.args[0]
    assert retry is not original
    assert retry.request.language == original.request.language == language


def test_single_file_goes_to_the_clipboard_without_typing(pipeline, monkeypatch):
    copied = Mock()
    monkeypatch.setattr(pipeline_module.copykitten, "copy", copied)
    pipeline.start("file.wav", output_mode="clipboard")
    pipeline.workers.start.call_args.args[0].finished.emit("File text.")
    copied.assert_called_once_with("File text.")
    pipeline._output.insert.assert_not_called()


def test_reverse_completion_and_changed_authorization_isolate_context(pipeline, monkeypatch):
    pipeline._config.update(
        rephrasing_api_url="https://chat.example/v1",
        rephrasing_key_profile_id="none",
        rephrasing_model="chat",
        post_rephrasing_entries=[{"kind": "instruction", "text": "do", "use_selection_context": True}],
    )
    monkeypatch.setattr(pipeline_module.message_dialog, "show_dialog", lambda *_args, **_kw: pipeline._ctx.tr("retry_button"))
    workers = pipeline.workers.start
    for selection in ("A", "B", ""):
        pipeline.start("test.wav", transformation_prompt="do", instruction_selected=True, selection_context=selection)
    first, second, file = [call.args[0] for call in workers.call_args_list]
    first.error.emit("failed", "test.wav")
    retry = workers.call_args.args[0]
    for worker, expected in [(file, ""), (second, "B"), (retry, "A")]:
        worker.finished.emit("order")
        assert workers.call_args.args[0].context == expected
    pipeline.start("test.wav", transformation_prompt="do", instruction_selected=True, selection_context="private")
    pipeline._config["post_rephrasing_entries"][0]["use_selection_context"] = False
    workers.call_args.args[0].finished.emit("withdrawn")
    assert pipeline._output.insert.call_args.args[0] == "withdrawn"
    pipeline.start("test.wav", transformation_prompt="do")
    pipeline._config["rephrasing_api_url"] = "https://other.invalid"
    workers.call_args.args[0].finished.emit("raw")
    assert pipeline._output.insert.call_args.args[0] == "raw"


@pytest.mark.parametrize("structured", [False, True])
def test_api_error_is_bounded_and_absent_from_logs(pipeline, tmp_path, monkeypatch, caplog, structured):
    import httpx

    from app.services.net import MAX_ERROR_DETAIL_CHARS

    path = tmp_path / "test.wav"
    path.write_bytes(b"test")
    marker = "sensitive-marker"
    caplog.set_level("DEBUG")
    response = httpx.Response(400, json={"error": {"message": marker * 1000}}) if structured else httpx.Response(400, text=marker * 1000)
    monkeypatch.setattr("app.services.transcription.request", lambda *a, **kw: response)
    dialog = Mock()
    monkeypatch.setattr(pipeline_module.message_dialog, "show_dialog", dialog)
    pipeline.start(str(path))
    pipeline.workers.start.call_args.args[0].run()
    assert marker not in caplog.text
    message = dialog.call_args.args[2]
    assert marker in message and len(message) < MAX_ERROR_DETAIL_CHARS + 500


def test_batches_run_fifo_and_ignore_duplicate_results_and_progress(pipeline, monkeypatch):
    copied = []
    monkeypatch.setattr(pipeline_module.copykitten, "copy", copied.append)
    pipeline.start_batch(["a1", "a2"], language="en")
    pipeline.start_batch(["b1", "b2"], language="de")
    workers = pipeline.workers.start
    for name in ("a1", "a2", "b1", "b2"):
        worker = workers.call_args.args[0]
        assert worker.audio_path == name
        assert worker.request.language == ("en" if name.startswith("a") else "de")
        worker.finished.emit(name)
        shown = pipeline._notifier.show.call_count
        worker.transcribing.emit()
        worker.finished.emit("late")
        assert pipeline._notifier.show.call_count == shown
    assert copied == ["a1\n\na2", "b1\n\nb2"]


def test_busy_clipboard_allows_copy_last_retry(pipeline, monkeypatch):
    copy = Mock(side_effect=[RuntimeError("busy"), None])
    monkeypatch.setattr(pipeline_module.copykitten, "copy", copy)
    pipeline.finalize_output("keep", output_mode="clipboard")
    assert not pipeline._notifier.show.call_args.kwargs.get("check")
    pipeline.copy_last_transcription()
    copy.assert_called_with("keep")
    assert copy.call_count == 2


def test_prepared_take_allows_profile_renames_but_rejects_revoked_rotation_keys(pipeline):
    config = pipeline._config
    config.update(
        api_endpoint="https://api.groq.com/openai/v1/audio/transcriptions",
        transcription_key_profile_id="a",
        groq_key_rotation=True,
        api_key_profiles=[{"id": key, "name": key, "provider": "groq", "key": "gsk-test-" + key} for key in ("a", "b")],
    )
    snapshot = deepcopy(config)
    config["api_key_profiles"][1]["name"] = "renamed"
    pipeline.start("one.wav", snapshot=snapshot)
    pipeline.workers.start.assert_called_once()
    config["api_key_profiles"].pop()
    pipeline.start("two.wav", snapshot=snapshot)
    pipeline.workers.start.assert_called_once()
    assert pipeline._notifier.show.call_args.args[0] == pipeline._ctx.tr("transcription_settings_changed_message")


def test_late_attempt_cannot_change_newer_diagnostics(pipeline):
    pipeline._config["api_endpoint"] = "https://user:secret@test.invalid/api?token=hidden#private"
    path = pipeline._ctx.recordings.new_path()
    pipeline.start(path)
    old = pipeline.workers.start.call_args.args[0]
    pipeline.start(path)
    new = pipeline.workers.start.call_args.args[0]
    new.finished.emit("new")
    old.diagnostics.emit({"stale": True})
    old.finished.emit("old")
    details = pipeline.recording_request(path)
    assert details["api_endpoint"] == "https://test.invalid/api"
    assert details["transcription"] == "new" and details["diagnostics"] is None


def test_history_keeps_the_original_of_a_rephrased_text_and_the_last_one_stays_last(pipeline, monkeypatch):
    copied = []
    monkeypatch.setattr(pipeline_module.copykitten, "copy", copied.append)
    pipeline._config.update(rephrasing_api_url="https://chat.example/v1", rephrasing_key_profile_id="none", rephrasing_model="chat")
    workers = pipeline.workers.start
    pipeline.start("one.wav", transformation_prompt="polish")
    workers.call_args.args[0].finished.emit("raw text")
    workers.call_args.args[0].finished.emit("polished text")
    pipeline.start("two.wav", output_mode="clipboard")
    workers.call_args.args[0].finished.emit("second")
    pipeline.start_batch(["a.wav", "b.wav"])
    for name in ("a", "b"):
        workers.call_args.args[0].finished.emit(name)
    assert [(entry.text, entry.original) for entry in pipeline.history] == [
        ("a\n\nb", ""),
        ("second", ""),
        ("polished text", "raw text"),
    ]
    pipeline.copy_from_history(pipeline.history[-1].original)
    pipeline.copy_last_transcription()
    assert copied[-2:] == ["raw text", "a\n\nb"]


@pytest.mark.parametrize("switched", [True, False])
def test_a_failed_transcription_can_be_sent_to_another_ready_provider(app_context, pipeline, monkeypatch, switched):
    groq, custom = "https://api.groq.com/openai/v1/audio/transcriptions", "https://test.invalid/api"
    app_context.config.update(
        transcription_custom_url=custom,
        transcription_key_profile_id="",
        api_key_profiles=[{"id": "g", "name": "Groq", "provider": "groq", "key": "gsk-test"},
                          {"id": "c", "name": "Server", "provider": "custom", "key": "test"}],
    )
    app_context.config.update(transcription_key_profile_id="c")

    def switch(provider):
        assert provider == "groq"
        if switched:
            app_context.config.update(api_endpoint=groq, transcription_key_profile_id="")
        return switched

    pipeline._switch_provider = switch
    dialog = Mock(return_value="Groq")
    monkeypatch.setattr(pipeline_module.message_dialog, "show_dialog", dialog)
    pipeline.start("dictation.wav", selection_context="context")
    pipeline.workers.start.call_args.args[0].error.emit("boom", "dictation.wav")
    assert dialog.call_args.kwargs["choices"][1] == ["Groq"]  # Neither the failed one nor OpenAI without a key.
    assert pipeline.workers.start.call_count == (2 if switched else 1)
    if switched:
        assert pipeline.workers.start.call_args.args[0].request.api_endpoint == groq


@pytest.mark.parametrize("expert, average, detail", [(True, -0.9, "logprob -0.90"), (False, -0.9, "result_note_doubtful"), (False, -0.1, "")])
def test_confidence_figures_are_for_expert_mode_only(pipeline, expert, average, detail):
    pipeline._config["expert_mode"] = expert
    timing = pipeline_module.OperationTiming("probe")
    timing.notes.update(avg_logprob=average, second_pass="first")
    pipeline._show_done("transcription_done_message", 1000, timing)
    shown = pipeline._notifier.show.call_args.kwargs.get("detail", "")
    assert bool(shown) == bool(detail)
    assert (pipeline._ctx.tr(detail) if detail.startswith("result_") else detail) in shown
