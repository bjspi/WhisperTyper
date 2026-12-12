"""Credential migration, explicit provider scoping and optional Groq round-robin rotation."""

from __future__ import annotations

from copy import deepcopy

import pytest

from app.core.api_keys import (
    NO_KEY_PROFILE_ID,
    GroqKeyRotation,
    auth_headers,
    is_local_endpoint,
    key_format_warning,
    masked_api_key,
    migrate_api_keys,
    provider_for_url,
    resolve_key_profile,
    selected_api_key,
    transcription_configured,
)
from app.core.constants import DEFAULT_CONFIG


@pytest.mark.parametrize(
    "key,expected",
    [
        ("", ""),
        ("short", "•••••"),
        ("12345678901234", "•" * 14),
        ("1234567890HIDDENabcd", "1234567890••••••abcd"),
        (" 1234567890HIDDENabcd ", "1234567890••••••abcd"),
    ],
)
def test_masked_api_key(key, expected):
    assert masked_api_key(key) == expected


@pytest.mark.parametrize("same_key,same_provider,count", [(True, True, 1), (False, True, 2), (True, False, 2)])
def test_legacy_keys_migrate_without_loss_or_cross_provider_sharing(same_key, same_provider, count):
    config = deepcopy(DEFAULT_CONFIG)
    config.update(api_key="sk-test-a", rephrasing_api_key="sk-test-a" if same_key else "sk-test-b")
    if not same_provider:
        config["rephrasing_api_url"] = "https://api.groq.com/openai/v1/chat/completions"
    assert migrate_api_keys(config)
    assert len(config["api_key_profiles"]) == count
    assert selected_api_key(config, "transcription") == "sk-test-a"
    assert selected_api_key(config, "rephrasing") == ("sk-test-a" if same_key else "sk-test-b")
    assert "api_key" not in config and "rephrasing_api_key" not in config
    snapshot = deepcopy(config)
    assert not migrate_api_keys(config)
    assert config == snapshot


def test_task_without_explicit_choice_uses_the_first_key_of_its_provider():
    config = deepcopy(DEFAULT_CONFIG)
    config.update(api_key="sk-test-a", rephrasing_api_key="")
    migrate_api_keys(config)
    assert config["rephrasing_key_profile_id"] == ""
    assert selected_api_key(config, "transcription") == "sk-test-a"
    assert selected_api_key(config, "rephrasing") == "sk-test-a"


@pytest.mark.parametrize("endpoint", ["https://api.openai.com.evil.test/v1", "https://evil.test/api.openai.com", "https://api.groq.com/v1"])
def test_selected_key_is_not_used_for_a_different_provider(endpoint):
    config = deepcopy(DEFAULT_CONFIG)
    config["api_key"] = "sk-test-a"
    migrate_api_keys(config)
    config["api_endpoint"] = endpoint
    assert selected_api_key(config, "transcription") == ""
    assert provider_for_url("https://API.OPENAI.COM/v1") == "openai"


def test_adding_legacy_key_preserves_existing_profiles_and_explicit_selection():
    config = rotation_config()
    config["api_key"] = "gsk-legacy-new"
    existing = deepcopy(config["api_key_profiles"])
    assert migrate_api_keys(config)
    assert config["api_key_profiles"][: len(existing)] == existing
    assert config["transcription_key_profile_id"] == "b"
    assert config["api_key_profiles"][-1]["key"] == "gsk-legacy-new"


@pytest.mark.parametrize("profiles", [None, {}, [{"id": "secret-value"}], ["secret-value"]])
def test_malformed_profiles_are_dropped_without_exposing_their_content(profiles, caplog):
    config = deepcopy(DEFAULT_CONFIG)
    config["api_key_profiles"] = profiles
    assert migrate_api_keys(config)
    assert config["api_key_profiles"] == []
    assert "secret-value" not in caplog.text


def test_hand_edited_profiles_are_repaired_instead_of_failing_startup(caplog):
    config = deepcopy(DEFAULT_CONFIG)
    config["api_key_profiles"] = [
        {"id": "a", "name": "Mine", "provider": " Groq ", "key": "gsk-secret-1"},
        {"id": "a", "name": "", "provider": "unknown", "key": "sk-secret-2"},
    ]
    config["api_key"] = 123  # Non-string legacy value is dropped, not fatal.
    assert migrate_api_keys(config)
    first, second = config["api_key_profiles"]
    assert first == {"id": "a", "name": "Mine", "provider": "groq", "key": "gsk-secret-1"}
    assert second["id"] != "a" and second["provider"] == "custom" and second["name"] == "Custom"
    assert "api_key" not in config
    assert "secret" not in caplog.text


def rotation_config():
    config = deepcopy(DEFAULT_CONFIG)
    config.update(
        api_endpoint="https://api.groq.com/openai/v1/audio/transcriptions",
        rephrasing_api_url="https://api.groq.com/openai/v1/chat/completions",
        transcription_key_profile_id="b",
        rephrasing_key_profile_id="a",
        groq_key_rotation=True,
        api_key_profiles=[
            {"id": "a", "name": "First", "provider": "groq", "key": "gsk-test-a"},
            {"id": "b", "name": "Second", "provider": "groq", "key": "gsk-test-b"},
            {"id": "c", "name": "Third", "provider": "groq", "key": "gsk-test-c"},
            {"id": "other", "name": "Other provider", "provider": "openai", "key": "sk-test"},
            {"id": "empty", "name": "Empty", "provider": "groq", "key": ""},
            {"id": "duplicate", "name": "Duplicate", "provider": "groq", "key": "gsk-test-a"},
            {"id": "bad", "name": "Invalid", "provider": "groq", "key": "gsk-\r\ninjected"},
        ],
    )
    return config


def test_rotation_starts_with_selected_key_and_skips_empty_duplicate_and_other_provider_keys():
    config = rotation_config()
    rotation = GroqKeyRotation()
    assert [rotation.next_key(config) for _ in range(5)] == ["gsk-test-b", "gsk-test-c", "gsk-test-a", "gsk-test-b", "gsk-test-c"]
    assert selected_api_key(config, "rephrasing") == "gsk-test-a"
    assert config["transcription_key_profile_id"] == "b"
    assert rotation.last_profile_id == "c"


def test_disabled_rotation_and_other_providers_use_only_the_chosen_key():
    config = rotation_config()
    config["groq_key_rotation"] = False
    rotation = GroqKeyRotation()
    assert [rotation.next_key(config) for _ in range(3)] == ["gsk-test-b"] * 3
    config["groq_key_rotation"] = True
    config["api_endpoint"] = "https://api.openai.com/v1/audio/transcriptions"
    config["transcription_key_profile_id"] = "other"
    assert [rotation.next_key(config) for _ in range(3)] == ["sk-test"] * 3


def test_stale_or_foreign_choice_falls_back_to_the_first_usable_key():
    config = rotation_config()
    config["groq_key_rotation"] = False
    for stale in ("deleted", "other", "empty", "bad"):  # unknown, other provider, unusable keys
        config["transcription_key_profile_id"] = stale
        assert resolve_key_profile(config, "transcription")["id"] == "a"
        rotation = GroqKeyRotation()
        assert rotation.next_key(config) == "gsk-test-a" and rotation.last_profile_id == "a"


def test_provider_without_a_usable_key_resolves_to_nothing():
    config = rotation_config()
    config["api_endpoint"] = "https://my-server.test/v1/audio/transcriptions"
    assert resolve_key_profile(config, "transcription") is None
    assert selected_api_key(config, "transcription") == ""
    assert GroqKeyRotation().next_key(config) == ""


def test_pool_or_selection_changes_restart_from_the_current_selected_key():
    config = rotation_config()
    rotation = GroqKeyRotation()
    assert rotation.next_key(config) == "gsk-test-b"
    config["transcription_key_profile_id"] = "a"
    assert rotation.next_key(config) == "gsk-test-a"
    config["api_key_profiles"][1]["key"] = "gsk-test-b-new"
    assert rotation.next_key(config) == "gsk-test-a"
    assert rotation.next_key(config) == "gsk-test-b-new"


def test_single_key_and_surrounding_whitespace_are_safe():
    config = rotation_config()
    config["api_key_profiles"] = [config["api_key_profiles"][1]]
    config["api_key_profiles"][0]["key"] = " \ngsk-test-b\n "
    rotation = GroqKeyRotation()
    assert rotation.next_key(config) == rotation.next_key(config) == "gsk-test-b"


@pytest.mark.parametrize(
    "provider, key, warning",
    [
        ("openai", "sk-proj-abc", None),
        ("openai", "gsk-abc", "validation_openai_key_prefix"),
        ("groq", " GSK_abc", None),
        ("groq", "sk-abc", "validation_groq_key_prefix"),
        ("custom", "anything", None),
    ],
)
def test_key_format_warning_is_a_hint_per_provider(provider, key, warning):
    assert key_format_warning(provider, key) == warning


@pytest.mark.parametrize(
    "url,local",
    [
        ("http://localhost:8000/v1/audio/transcriptions", True),
        ("http://LOCALHOST./x", True),
        ("http://127.0.0.1:9000/x", True),
        ("http://127.1.2.3/x", True),
        ("http://[::1]:8000/x", True),
        ("http://whisper.localhost/x", True),
        ("http://192.168.1.5/x", False),
        ("https://api.groq.com/x", False),
        ("http://localhost.example.com/x", False),
        ("not a url", False),
    ],
)
def test_local_endpoints_are_recognized(url, local):
    assert is_local_endpoint(url) is local


def test_a_custom_endpoint_can_go_without_a_key():
    config = {
        "api_endpoint": "http://localhost:8000/v1/audio/transcriptions",
        "api_key_profiles": [],
        "transcription_key_profile_id": NO_KEY_PROFILE_ID,
    }
    assert transcription_configured(config)
    assert selected_api_key(config, "transcription") == ""
    assert GroqKeyRotation().next_key(config) == ""
    assert auth_headers("") == {} and auth_headers("k") == {"Authorization": "Bearer k"}
    # Official providers always need a key.
    assert not transcription_configured({**config, "api_endpoint": "https://api.openai.com/v1/audio/transcriptions"})


@pytest.mark.parametrize("hedging,quality", [(False, False), (True, False), (True, True)])
def test_backups_do_not_advance_the_next_primary(hedging, quality):
    from app.services.transcription_requests import build_request, configured_target

    config = rotation_config()
    config.update(
        api_key_profiles=config["api_key_profiles"][: 3 if quality else 2],
        transcription_hedging=hedging,
        transcription_second_pass="always" if quality else "off",
        model="whisper-large-v3",
    )
    rotation = GroqKeyRotation()
    requests = [build_request(config, "a.wav", configured_target(config), rotation, str(i), "wav") for i in range(4)]
    expected = "bcab" if quality else "baba"
    assert [r.api_key for r in requests] == [f"gsk-test-{key}" for key in expected]
    assert requests[0].hedge_api_key == (requests[1].api_key if hedging else None)
    assert requests[0].second_pass_api_key == (requests[2].api_key if quality else None)
