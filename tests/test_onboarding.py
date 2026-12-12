"""The first-start guide: its answers set up the configuration by the same rules as the settings."""

from __future__ import annotations

import copy

import pytest

from app.core.api_keys import rephrasing_configured, resolve_key_profile, transcription_configured
from app.core.constants import DEFAULT_CONFIG
from app.core.onboarding import ApiAccess, OnboardingChoices, apply_languages, apply_onboarding
from app.core.prompts import (
    DEFAULT_ENGLISH_PROMPTS,
    DEFAULT_INSTRUCTION_CAPTIONS,
    DEFAULT_LIVEPROMPT_SYSTEM_PROMPTS,
    DEFAULT_TRANSCRIPTION_PROMPTS,
    first_start_transformations,
)


@pytest.fixture
def config() -> dict:
    """A new installation started in English."""
    fresh = copy.deepcopy(DEFAULT_CONFIG)
    fresh.update(
        api_key_profiles=[],
        ui_language="en",
        input_language="en",
        prompt=DEFAULT_TRANSCRIPTION_PROMPTS["en"].strip(),
        rephrasing_enabled=False,
        onboarding_done=False,
        post_rephrasing_entries=first_start_transformations("en"),
    )
    return fresh


def test_german_languages_also_set_the_prompts_to_german(config):
    apply_languages(config, "de", "de")
    assert config["ui_language"] == config["input_language"] == "de"
    assert config["prompt"] == DEFAULT_TRANSCRIPTION_PROMPTS["de"].strip()
    instruction, english = config["post_rephrasing_entries"]
    assert instruction["caption"] == DEFAULT_INSTRUCTION_CAPTIONS["de"]
    assert instruction["text"] == DEFAULT_LIVEPROMPT_SYSTEM_PROMPTS["de"].strip()
    assert english["text"] == DEFAULT_ENGLISH_PROMPTS["de"].strip()


def test_the_transcription_prompt_follows_the_spoken_language(config):
    apply_languages(config, "de", "fr")
    assert config["prompt"] == DEFAULT_TRANSCRIPTION_PROMPTS["fr"].strip()


def test_an_edited_prompt_stays_with_its_input_language(config):
    config["input_language"] = "en"
    config["prompt"] = "My own words"
    apply_languages(config, "de", "en")
    assert config["prompt"] == "My own words"
    apply_languages(config, "de", "de")
    assert config["prompt"] == DEFAULT_TRANSCRIPTION_PROMPTS["de"].strip()
    assert config["transcription_prompts"] == {"en": "My own words"}


def test_api_transcription_with_rephrasing_switched_off(config):
    apply_onboarding(config, OnboardingChoices("de", "de", ApiAccess("groq", " gsk_abc "), None))
    assert config["api_endpoint"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert config["model"] == "whisper-large-v3-turbo"
    assert config["api_key_profiles"][0]["key"] == "gsk_abc"
    assert transcription_configured(config) and not rephrasing_configured(config)
    assert not config["local_engine_setup_pending"]


def test_one_key_for_both_tasks_is_stored_once(config):
    access = ApiAccess("openai", "sk-abc")
    apply_onboarding(config, OnboardingChoices("en", "en", access, access))
    assert [profile["key"] for profile in config["api_key_profiles"]] == ["sk-abc"]
    assert transcription_configured(config) and rephrasing_configured(config)
    assert resolve_key_profile(config, "rephrasing")["key"] == "sk-abc"
    assert config["model"] == DEFAULT_CONFIG["model"]
    assert config["rephrasing_model"] == DEFAULT_CONFIG["rephrasing_model"]


def test_local_transcription_stays_pending_for_the_background_setup(config):
    apply_onboarding(config, OnboardingChoices("de", "de", None, ApiAccess("groq", "gsk_abc")))
    assert config["api_endpoint"].startswith("local://")
    assert config["local_engine_enabled"] and config["local_engine_setup_pending"]
    assert "groq" in config["rephrasing_api_url"] and config["rephrasing_enabled"]


def test_a_missing_key_adds_no_profile_and_settings_stay_incomplete(config):
    apply_onboarding(config, OnboardingChoices("en", "en", ApiAccess("openai"), None))
    assert config["api_key_profiles"] == [] and not transcription_configured(config)
