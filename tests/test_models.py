"""Per-model capabilities from the curated catalog decide the request fields."""

from __future__ import annotations

from app.core.models import (
    REPHRASING_MODELS,
    prompt_token_limit,
    rephrasing_supports_temperature,
    transcription_form_fields,
)


def test_temperature_support_depends_on_default_reasoning_and_provider():
    assert not rephrasing_supports_temperature("gpt-6-luna")
    assert rephrasing_supports_temperature("gpt-5.4-mini")
    assert rephrasing_supports_temperature("openai/gpt-oss-20b")


def test_dated_snapshot_and_display_annotation_share_the_catalog_entry():
    assert not rephrasing_supports_temperature("gpt-5-mini-2025-08-07")
    assert not rephrasing_supports_temperature("GPT-5-Mini (openai)")


def test_unlisted_model_is_treated_as_a_plain_compatible_model():
    assert rephrasing_supports_temperature("my-local-llm")
    assert transcription_form_fields("my-whisper", "Hello", 0.2, "de") == {
        "model": "my-whisper",
        "prompt": "Hello",
        "temperature": 0.2,
        "language": "de",
    }


def test_transcription_fields_follow_the_model_capabilities():
    assert transcription_form_fields("gpt-4o-transcribe-diarize", "Hello", 0.2, "de") == {
        "model": "gpt-4o-transcribe-diarize",
        "response_format": "json",
        "chunking_strategy": "auto",
        "language": "de",
    }
    assert transcription_form_fields("gpt-transcribe", "Hello", 0.2, "de") == {
        "model": "gpt-transcribe",
        "prompt": "Hello",
        "languages[]": "de",
    }
    assert prompt_token_limit("whisper-large-v3") == 224
    assert prompt_token_limit("gpt-4o-transcribe") is None


def test_a_model_takes_a_temperature_only_when_it_does_not_reason_by_default():
    for model_id, spec in REPHRASING_MODELS.items():
        if spec.provider == "openai" and spec.reasoning_efforts:
            assert spec.temperature == (spec.default_reasoning == "none"), model_id
