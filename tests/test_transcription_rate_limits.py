"""Groq rate limits through the shared request builder and the real upload workflow."""

from __future__ import annotations

import logging
import threading
from copy import deepcopy
from unittest.mock import Mock

import httpx
import pytest

from app.core import api_keys
from app.core.api_keys import GroqKeyRotation, provider_endpoint
from app.core.constants import DEFAULT_CONFIG
from app.core.timing import OperationTiming
from app.services import transcription
from app.services.transcription_requests import build_request, configured_target


@pytest.fixture
def config():
    settings = deepcopy(DEFAULT_CONFIG)
    settings.update(
        api_endpoint=provider_endpoint("groq", "transcription"),
        model="whisper-large-v3-turbo",
        groq_key_rotation=True,
        transcription_key_profile_id="b",
        api_key_profiles=[{"id": key, "name": key, "provider": "groq", "key": f"gsk-test-{key}"} for key in "abc"],
    )
    return settings


@pytest.fixture
def recording(tmp_path):
    source = tmp_path / "recording.wav"
    source.write_bytes(b"recorded audio")
    return source


def run(config, recording, rotation):
    timing = OperationTiming("recording")
    req = build_request(config, str(recording), configured_target(config), rotation, timing.operation_id, "wav")
    return transcription.transcribe(
        req, timing, lambda key, **values: values.get("details", key), on_compressing=Mock(), on_transcribing=Mock()
    )


def limited(retry_after=None):
    return httpx.Response(
        429,
        headers={"Retry-After": retry_after} if retry_after else {},
        json={"error": {"message": "Requests per day exhausted", "code": "rate_limit_exceeded", "type": "requests"}},
    )


def scripted_api(monkeypatch, *responses):
    attempts = []
    replies = iter(responses)

    def request(method, url, **kwargs):
        body = kwargs["files"]["file"][1]
        assert (body if isinstance(body, bytes) else body.read()) == b"recorded audio"
        attempts.append(kwargs["headers"]["Authorization"])
        return next(replies)

    monkeypatch.setattr(transcription, "request", request)
    return attempts


@pytest.mark.parametrize("hedging", [False, True])
def test_fast_429_retries_same_audio_in_order_and_skips_duplicates(config, recording, monkeypatch, caplog, hedging):
    config["transcription_hedging"] = hedging
    config["api_key_profiles"].append({"id": "copy", "name": "Duplicate", "provider": "groq", "key": " gsk-test-c "})
    attempts = scripted_api(monkeypatch, limited(), limited("malformed"), httpx.Response(200, json={"text": "Success"}))
    with caplog.at_level(logging.INFO):
        assert run(config, recording, GroqKeyRotation()) == "Success"
    assert attempts == ["Bearer gsk-test-b", "Bearer gsk-test-c", "Bearer gsk-test-a"]
    assert "gsk-test-" not in caplog.text
    assert config["transcription_key_profile_id"] == "b"


def test_all_limited_stops_after_one_cycle_and_keeps_source_and_error(config, recording, monkeypatch):
    attempts = scripted_api(monkeypatch, limited(), limited(), limited())
    with pytest.raises(transcription.TranscriptionError, match="rate_limit_exceeded"):
        run(config, recording, GroqKeyRotation())
    assert attempts == ["Bearer gsk-test-b", "Bearer gsk-test-c", "Bearer gsk-test-a"]
    assert recording.read_bytes() == b"recorded audio"


@pytest.mark.parametrize("status", [401, 403, 500])
def test_other_errors_stop_rotation(config, recording, monkeypatch, status):
    attempts = scripted_api(monkeypatch, limited(), httpx.Response(status, text="Different error"))
    with pytest.raises(transcription.TranscriptionError, match="Different error"):
        run(config, recording, GroqKeyRotation())
    assert attempts == ["Bearer gsk-test-b", "Bearer gsk-test-c"]


@pytest.mark.parametrize("mode", ["disabled", "single", "openai"])
def test_no_fallback_without_an_enabled_groq_pool(config, recording, monkeypatch, mode):
    if mode == "disabled":
        config["groq_key_rotation"] = False
    elif mode == "single":
        config["api_key_profiles"] = config["api_key_profiles"][1:2]
    else:
        config["api_endpoint"] = provider_endpoint("openai", "transcription")
        config["api_key_profiles"].append({"id": "o", "name": "OpenAI", "provider": "openai", "key": "sk-test"})
    attempts = scripted_api(monkeypatch, limited())
    with pytest.raises(transcription.TranscriptionError, match="rate_limit_exceeded"):
        run(config, recording, GroqKeyRotation())
    assert attempts == ["Bearer sk-test" if mode == "openai" else "Bearer gsk-test-b"]


def test_retry_after_skips_limited_key_until_deadline(config, recording, monkeypatch):
    clock = Mock()
    clock.monotonic.return_value = 10.0
    monkeypatch.setattr(api_keys, "time", clock)
    success = httpx.Response(200, json={"text": "Success"})
    attempts = scripted_api(monkeypatch, limited("864.5"), *([success] * 6))
    rotation = GroqKeyRotation()
    for _ in range(4):
        run(config, recording, rotation)
    assert attempts == [f"Bearer gsk-test-{key}" for key in "bccac"]
    clock.monotonic.return_value += 865
    run(config, recording, rotation)
    run(config, recording, rotation)
    assert attempts[-2:] == ["Bearer gsk-test-a", "Bearer gsk-test-b"]


def test_hedge_already_used_the_second_key_when_both_attempts_hit_limits(config, recording, monkeypatch):
    config.update(transcription_hedging=True, transcription_hedging_wait_s=0.2)
    hedge_started = threading.Event()
    attempts = []

    def request(method, url, **kwargs):
        key = kwargs["headers"]["Authorization"]
        attempts.append(key)
        if key == "Bearer gsk-test-b":
            kwargs["on_phase"]("request_sent")
            assert hedge_started.wait(5)
            return limited()
        if key == "Bearer gsk-test-c":
            hedge_started.set()
            return limited()
        return httpx.Response(200, json={"text": "Success"})

    monkeypatch.setattr(transcription, "request", request)
    assert run(config, recording, GroqKeyRotation()) == "Success"
    assert attempts == ["Bearer gsk-test-b", "Bearer gsk-test-c", "Bearer gsk-test-a"]
